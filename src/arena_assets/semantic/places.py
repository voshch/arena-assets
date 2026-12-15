"""Placement volumes proposed from the mesh and reviewed by a vision language model on numbered renders, and their merge into source annotations."""

from __future__ import annotations

import math
import typing
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from arena_assets.impl import ANNOTATION_NAME
from arena_assets.impl.articulation import obj_to_model
from arena_assets.semantic.seats import Gemini, dump_yaml, object_annotations, write_atomic
from arena_assets.semantic.taxonomy import parse_tags
from arena_assets.utils.geom import BoundingBox
from arena_assets.utils.logging import get_logger
from arena_assets.utils.mesh_io import read_mesh

if typing.TYPE_CHECKING:
    from arena_simulation_setup.utils.affordance import Volume

logger = get_logger("semantic.places")

PLACE_TAG = "hoi::place"
PLACE_KINDS = ("table", "desk", "counter", "shelf", "cabinet", "cart", "container")
SITTING_KINDS = ("chair", "sofa", "bench", "stool", "bed")

IMAGE_PX = 800
MARGIN_PX = 50
MAX_DRAWN = 60000
OPEN_HEIGHT = 0.15
FRONT_VIEWS = {
    "-y": ((0, 1), (2, 1), (1, -1)),
    "+x": ((1, 1), (2, 1), (0, 1)),
    "+y": ((0, -1), (2, 1), (1, 1)),
    "-x": ((1, -1), (2, 1), (0, -1)),
}
PALETTE = ((230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (0, 128, 128), (170, 110, 40))

NAMES_PROMPT = """For each object below, given as asset path and description, say whether an item such as a cup, a box or a tool can be set down on top of it or inside it.
Tables, desks, counters, shelves, bookcases, cabinets with a top or drawers, carts, trays and storage containers can hold items.
Chairs, sofas, benches, stools, beds, lamps, appliances and decoration without a flat surface cannot.
Answer with every asset path exactly as given."""

PLACES_PROMPT = """You review candidate surfaces on one piece of furniture where an item such as a cup, a box or a tool may be set down and rest.
Two renders show the object with the candidates drawn and numbered, lighter parts nearer to the camera: a top-down view (+y up, +x right) and a front view (z up) from the side most candidates are open to. A candidate is a free rectangle at a floor height found in the mesh. A closed one has a ceiling, an open-top one has none.
Keep the numbers of candidates that are real surfaces to set items on: table and desk tops, counter tops, shelf boards, cart trays, the bottom of a drawer or a bin, a flat top of a cabinet.
Drop sink basins, footrests, ledges, steps, cushions, seats, surfaces of a different object, rectangles in a gap too low to hold an item, and anything a person would not put things on.
Return an empty list when none qualifies."""

NAMES_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "objects": {
            "type": "ARRAY",
            "items": {"type": "OBJECT", "properties": {"path": {"type": "STRING"}, "place": {"type": "BOOLEAN"}}, "required": ["path", "place"]},
        }
    },
    "required": ["objects"],
}

KEEP_SCHEMA = {
    "type": "OBJECT",
    "properties": {"keep": {"type": "ARRAY", "items": {"type": "INTEGER"}}},
    "required": ["keep"],
}


def _tags(path: Path) -> dict[str, list[str]]:
    return parse_tags((yaml.safe_load(path.read_text()) or {}).get("tags") or [])


def classify(files: Mapping[str, Path]) -> tuple[list[str], list[str]]:
    """Assets tagged hoi::place, and the untagged ones whose kind can hold items and is not a sitting kind."""
    tagged, candidates = [], []
    for asset, path in files.items():
        grouped = _tags(path)
        kinds = set(grouped.get("kind", []))
        if "place" in grouped.get("hoi", []):
            tagged.append(asset)
        elif kinds & set(PLACE_KINDS) and not kinds & set(SITTING_KINDS):
            candidates.append(asset)
    return tagged, candidates


def parse_placeable(response: Mapping[str, typing.Any], assets: Iterable[str]) -> set[str]:
    known = set(assets)
    return {entry["path"] for entry in response.get("objects") or () if entry.get("place") is True and entry.get("path") in known}


def built_mesh(renders: Path, asset: str) -> tuple[np.ndarray, np.ndarray, BoundingBox] | None:
    """Vertices in the model frame, triangles and bounding box of the built OBJ of an asset, None when the build left none."""
    name = Path(asset).name
    annotation = renders / asset / ANNOTATION_NAME
    obj = renders / asset / f"{name}.obj"
    obj = obj / f"{name}.obj" if obj.is_dir() else obj
    if not (annotation.is_file() and obj.is_file()):
        return None
    points, triangles = read_mesh(obj)
    return obj_to_model(points), triangles, BoundingBox(yaml.safe_load(annotation.read_text())["bounding_box"])


def _pixels(extents: tuple[tuple[float, float], tuple[float, float]], scale: float, a: float | np.ndarray, b: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return MARGIN_PX + (np.asarray(a) - extents[0][0]) * scale, IMAGE_PX - MARGIN_PX - (np.asarray(b) - extents[1][0]) * scale


def _signed(side: tuple[float, float], sign: int) -> tuple[float, float]:
    return (side[0], side[1]) if sign > 0 else (-side[1], -side[0])


def _font() -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=22)


def _scene(canvas: Image.Image, triangles_px: np.ndarray, shades: np.ndarray) -> None:
    draw = ImageDraw.Draw(canvas)
    for polygon, shade in zip(triangles_px.tolist(), shades.tolist(), strict=True):
        draw.polygon([tuple(corner) for corner in polygon], fill=(shade, shade, shade))


def _drawn(corners: np.ndarray) -> np.ndarray:
    if len(corners) <= MAX_DRAWN:
        return corners
    return corners[np.linspace(0, len(corners) - 1, MAX_DRAWN).astype(np.int64)]


def front_side(volumes: Sequence[Volume]) -> str:
    """The side most volumes are open to, closed ones counting before open-top ones."""
    closed = [volume for volume in volumes if not math.isinf(volume.bbox[2][1])]
    votes = Counter(side for volume in closed or volumes for side in volume.access)
    return max(FRONT_VIEWS, key=lambda side: votes[side])


def render_views(points: np.ndarray, triangles: np.ndarray, volumes: Sequence[Volume], bbox: BoundingBox, directory: Path) -> tuple[Path, Path]:
    """Top-down and front PNGs of the mesh with every volume drawn as a numbered colored box, numbered from 1."""
    corners = _drawn(np.asarray(points, np.float64)[np.asarray(triangles, np.int64)])
    rise = OPEN_HEIGHT * max(bbox.max_z - bbox.min_z, 0.1)
    boxes = [(x, y, (floor, floor + rise if math.isinf(ceiling) else ceiling)) for x, y, (floor, ceiling) in (volume.bbox for volume in volumes)]
    sides = ((bbox.min_x, bbox.max_x), (bbox.min_y, bbox.max_y), (bbox.min_z, max([bbox.max_z, *(box[2][1] for box in boxes)])))
    paths = []
    for view, (right, up, near) in (("topdown", ((0, 1), (1, 1), (2, 1))), ("front", FRONT_VIEWS[front_side(volumes)])):
        (u, u_sign), (v, _), (w, w_sign) = right, up, near
        extents = (_signed(sides[u], u_sign), sides[v])
        span = max(extents[0][1] - extents[0][0], extents[1][1] - extents[1][0], 1e-6)
        scale = (IMAGE_PX - 2 * MARGIN_PX) / span

        canvas = Image.new("RGB", (IMAGE_PX, IMAGE_PX), (255, 255, 255))
        depth = corners[..., w].mean(axis=1) * w_sign
        order = np.argsort(depth)
        px, py = _pixels(extents, scale, corners[order][..., u] * u_sign, corners[order][..., v])
        low, high = float(depth.min()), float(depth.max())
        shades = (90 + 120 * (depth[order] - low) / (high - low if high > low else 1.0)).astype(np.int64)
        _scene(canvas, np.stack([px, py], axis=-1), shades)
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for index, volume_box in enumerate(boxes, start=1):
            color = PALETTE[(index - 1) % len(PALETTE)]
            u_min, u_max = _signed(volume_box[u], u_sign)
            left, top = _pixels(extents, scale, u_min, volume_box[v][1])
            right_px, bottom = _pixels(extents, scale, u_max, volume_box[v][0])
            box = (float(left), float(top), float(right_px), float(bottom))
            draw.rectangle(box, fill=(*color, 90), outline=(*color, 255), width=3)
            draw.text((box[0] + 4, box[1] + 2), str(index), fill=(*color, 255), font=_font())
        paths.append(directory / f"{view}.png")
        Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB").save(paths[-1])
    return paths[0], paths[1]


def describe_volumes(volumes: Sequence[Volume]) -> str:
    lines = []
    for index, volume in enumerate(volumes, start=1):
        (x_min, x_max), (y_min, y_max), (floor, ceiling) = volume.bbox
        top = "open top" if math.isinf(ceiling) else f"ceiling {ceiling:.2f} m"
        lines.append(f"{index}: x {x_min:.2f} to {x_max:.2f}, y {y_min:.2f} to {y_max:.2f}, floor {floor:.2f} m, {top}, open sides {' '.join(volume.access) or 'none'}")
    return "\n".join(lines)


def parse_keep(response: Mapping[str, typing.Any], count: int) -> set[int]:
    """Candidate numbers of one model answer inside 1 to count."""
    return {number for number in response.get("keep") or () if isinstance(number, int) and not isinstance(number, bool) and 1 <= number <= count}


def consensus_keep(samples: Sequence[set[int]]) -> list[int]:
    """Numbers kept in a strict majority of the samples, ascending."""
    votes = Counter(number for sample in samples for number in sample)
    return sorted(number for number, count in votes.items() if count * 2 > len(samples))


def review_asset(gemini: Gemini, asset: str, points: np.ndarray, triangles: np.ndarray, bbox: BoundingBox, directory: Path, samples: int) -> tuple[list[Volume], list[Volume]]:
    """The mesh proposals of an asset and the ones the model keeps by consensus over samples answers."""
    from arena_assets.utils.affordance import place_volumes

    proposals = place_volumes(points, triangles, ((bbox.min_x, bbox.max_x), (bbox.min_y, bbox.max_y)), bbox.min_z)
    if not proposals:
        return [], []
    topdown, front = render_views(points, triangles, proposals, bbox, directory)
    width, depth, height = bbox.max_x - bbox.min_x, bbox.max_y - bbox.min_y, bbox.max_z - bbox.min_z
    contents: list[object] = [PLACES_PROMPT, f"Object {Path(asset).name}, {width:.2f} m wide, {depth:.2f} m deep and {height:.2f} m high. Candidates:\n{describe_volumes(proposals)}", f"Top-down view, then front view from the {front_side(proposals)} side:", gemini.image(topdown), gemini.image(front)]
    answers: list[set[int]] = []
    error: Exception | None = None
    for _ in range(samples):
        try:
            answers.append(parse_keep(gemini.ask(contents, KEEP_SCHEMA), len(proposals)))
        except Exception as e:
            error = e
            logger.warning("%s: dropped an answer, %r", asset, e)
    if not answers:
        raise RuntimeError(f"{asset}: all {samples} answers failed, last {error!r}")
    return proposals, [proposals[number - 1] for number in consensus_keep(answers)]


def _validated(asset: str, entry: object, sit: Sequence[typing.Any]) -> tuple[bool, list[dict[str, typing.Any]]]:
    if not isinstance(entry, Mapping) or not isinstance(entry.get("place", []), list | tuple):
        raise ValueError(f"{asset}: a place proposal is {{tag: bool, place: [volumes]}}, got {entry!r}")
    from arena_simulation_setup.utils.affordance import Volume, structure_affordances

    volumes = list(entry.get("place") or ())
    for index, volume in enumerate(volumes):
        try:
            if not Volume.parse(volume).built:
                raise ValueError("it has no floor and ceiling, review keeps three-side bboxes")
        except (TypeError, ValueError) as e:
            raise ValueError(f"{asset}: place volume {index} is invalid, {e}") from e
    try:
        structure_affordances({"sit": sit, "place": volumes})
    except ValueError as e:
        raise ValueError(f"{asset}: {e}") from e
    return bool(entry.get("tag")), [dict(volume) for volume in volumes]


def apply_places(proposals: Mapping[str, typing.Any], source: Path, *, overwrite: bool = False) -> tuple[list[str], list[str]]:
    """Write reviewed place volumes and the hoi::place tag into the source annotations without touching sit slots, returning the written and the skipped assets, all validated before any write."""
    skipped = []
    files = object_annotations(source)
    changes: list[tuple[str, Path, dict]] = []
    for asset, entry in proposals.items():
        path = files.get(asset)
        if path is None:
            logger.warning("No source annotation for %s under %s", asset, source)
            skipped.append(asset)
            continue
        data = yaml.safe_load(path.read_text()) or {}
        affordances = data.get("affordances") or {}
        tag, volumes = _validated(asset, entry, affordances.get("sit") or [])
        if "place" in affordances and not overwrite:
            skipped.append(asset)
            continue
        tags = list(data.get("tags") or [])
        changed = False
        if tag and PLACE_TAG not in tags:
            data["tags"] = [*tags, PLACE_TAG]
            changed = True
        if volumes:
            affordances["place"] = volumes
            data["affordances"] = affordances
            changed = True
        elif "place" in affordances:
            affordances.pop("place")
            if not affordances:
                data.pop("affordances")
            changed = True
        if changed:
            changes.append((asset, path, data))
    for _, path, data in changes:
        write_atomic(path, dump_yaml(data))
    return [asset for asset, _, _ in changes], skipped
