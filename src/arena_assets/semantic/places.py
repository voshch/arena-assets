"""Placement volumes proposed from the mesh and filtered by kind and shape rules, and their merge into source annotations."""

from __future__ import annotations

import math
import typing
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import attrs
import numpy as np
import shapely
import shapely.affinity
import shapely.geometry
import yaml

from arena_assets.impl import ANNOTATION_NAME
from arena_assets.impl.articulation import drawer_meshes, drawer_travel, obj_to_model, rest_mesh, static_mesh, structure_articulation
from arena_assets.semantic.seats import dump_yaml, object_annotations, write_atomic
from arena_assets.semantic.taxonomy import parse_tags
from arena_assets.utils.geom import BoundingBox
from arena_assets.utils.logging import get_logger
from arena_assets.utils.mesh_io import read_mesh

if typing.TYPE_CHECKING:
    from arena_simulation_setup.utils.affordance import Volume

    from arena_assets.utils.affordance import Triangles

logger = get_logger("semantic.places")

Mesh = tuple[np.ndarray, np.ndarray]
LinkSplit = tuple[Mesh, dict[str, Mesh], dict[str, np.ndarray], Mesh]
DRAWER_FLOOR_MARGIN = 0.05
MIN_VOLUME_HEIGHT = 0.05
MIN_VOLUME_WIDTH = 0.1
FIT_STEPS = 14
SIDES = {"-x": (0, 1), "+x": (0, -1), "-y": (1, 1), "+y": (1, -1)}

PLACE_TAG = "hoi::place"
PLACE_KINDS = ("table", "desk", "counter", "shelf", "cabinet", "cart", "container")
SITTING_KINDS = ("chair", "sofa", "bench", "stool", "bed")

HOT_KINDS = frozenset({"cookware", "sanitary"})
HOUSING_KINDS = frozenset({"equipment", "appliance", "dispenser", "digital_system"})
SOFT_KINDS = frozenset({"bag"})
MIN_ROOM_SHARE = 0.5
MIN_COMPARTMENT_WIDTH = 0.15
MIN_HEADROOM = 0.15
MIN_TOP_AREA = 0.05
LYING_USES = frozenset({"lie"})
FLOOR_POCKET_HEIGHT = 0.05
POCKET_HEADROOM = 0.2

NAMES_PROMPT = """For each object below, given as asset path and description, say whether an item such as a cup, a box or a tool can be set down on top of it or inside it.
Tables, desks, counters, shelves, bookcases, cabinets with a top or drawers, carts, trays and storage containers can hold items.
Chairs, sofas, benches, stools, beds, lamps, appliances and decoration without a flat surface cannot.
Answer with every asset path exactly as given."""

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


def link_split(renders: Path, asset: str) -> tuple[bool, LinkSplit | None]:
    """Whether the asset is articulated, and its static mesh without moving links with the drawer link meshes, None when the renders have no link meshes."""
    data = yaml.safe_load((renders / asset / ANNOTATION_NAME).read_text()) or {}
    articulation = structure_articulation(data.get("articulation"))
    if articulation is None:
        return False, None
    static, rest = static_mesh(renders / asset, articulation), rest_mesh(renders / asset, articulation)
    return True, None if static is None or rest is None else (static, drawer_meshes(renders / asset, articulation), drawer_travel(articulation), rest)


@attrs.frozen(eq=False)
class WholeMesh:
    """The whole mesh at joint 0 as gathered triangles, the drawer links apart, with each drawer link's travel."""

    rest: Triangles
    drawers: dict[str, Triangles]
    travel: dict[str, np.ndarray]


def whole_mesh(split: LinkSplit) -> WholeMesh:
    """The gathered triangles of a link split for full_mesh_violations."""
    from arena_assets.utils.affordance import Triangles

    _, drawers, travel, rest = split
    return WholeMesh(Triangles.of(*rest), {link: Triangles.of(*mesh) for link, mesh in drawers.items()}, travel)


def _moved(volume: Volume, shift: np.ndarray) -> Volume:
    from arena_simulation_setup.utils.affordance import Volume

    floor, ceiling = volume.bbox[2]
    footprint = shapely.affinity.translate(volume.footprint, float(shift[0]), float(shift[1]))
    return Volume.region(footprint, (floor + float(shift[2]), ceiling + float(shift[2])))


def full_mesh_violations(volume: Volume, whole: WholeMesh) -> int:
    """Triangles of the whole mesh at joint 0 crossing the volume, plus for a link volume those of the mesh with that link pulled out by its travel."""
    from arena_assets.utils.affordance import prism_violations

    count = prism_violations(whole.rest, volume) + sum(prism_violations(mesh, volume) for mesh in whole.drawers.values())
    if volume.link is not None:
        moved = _moved(volume, whole.travel[volume.link])
        count += prism_violations(whole.rest, moved) + sum(prism_violations(mesh, moved) for link, mesh in whole.drawers.items() if link != volume.link)
    return count


def _measure(volume: Volume, ceiling_cap: float) -> float:
    floor, ceiling = volume.bbox[2]
    return volume.footprint.area * (min(ceiling, ceiling_cap) - floor)


def _pulled(volume: Volume, side: str, inset: float) -> Volume | None:
    """The volume with its footprint cut back by inset from the open side, its largest remaining piece."""
    from arena_simulation_setup.utils.affordance import Volume

    (x_min, x_max), (y_min, y_max) = volume.bbox[:2]
    cuts = {"-x": (x_min + inset, y_min, x_max, y_max), "+x": (x_min, y_min, x_max - inset, y_max), "-y": (x_min, y_min + inset, x_max, y_max), "+y": (x_min, y_min, x_max, y_max - inset)}
    kept = volume.footprint.intersection(shapely.geometry.box(*cuts[side]))
    parts = [part for part in shapely.get_parts(kept) if isinstance(part, shapely.Polygon) and not part.is_empty]
    if not parts:
        return None
    return Volume.region(max(parts, key=lambda part: part.area), volume.bbox[2], facing=volume.facing, link=volume.link, access=volume.access)


def _shrunk(volume: Volume, whole: WholeMesh) -> Volume | None:
    """The volume itself when it clears the whole mesh, else its largest shrink that does, lowering the ceiling or pulling in an open face, None when none keeps MIN_VOLUME_HEIGHT and MIN_VOLUME_WIDTH."""
    if full_mesh_violations(volume, whole) == 0:
        return volume
    (x_min, x_max), (y_min, y_max), (floor, ceiling) = volume.bbox
    cap = floor + 1.0 if math.isinf(ceiling) else ceiling
    candidates: list[Volume] = []

    def lowered(top: float) -> Volume:
        return attrs.evolve(volume, bbox=(volume.bbox[0], volume.bbox[1], (floor, top)))

    if cap - floor > MIN_VOLUME_HEIGHT:
        top = floor + MIN_VOLUME_HEIGHT
        if full_mesh_violations(lowered(top), whole) == 0:
            low, high = top, cap
            for _ in range(FIT_STEPS):
                middle = (low + high) / 2
                low, high = (middle, high) if full_mesh_violations(lowered(middle), whole) == 0 else (low, middle)
            candidates.append(lowered(round(low - 0.001, 3)))
    for side in volume.access:
        if side not in SIDES:
            continue
        axis, _ = SIDES[side]
        extent = (x_max - x_min, y_max - y_min)[axis]
        if extent <= MIN_VOLUME_WIDTH:
            continue

        def pulled(inset: float, side: str = side) -> Volume | None:
            return _pulled(volume, side, inset)

        def clear(inset: float, pulled: typing.Callable[[float], Volume | None] = pulled) -> bool:
            shrunk = pulled(inset)
            return shrunk is not None and full_mesh_violations(shrunk, whole) == 0

        low, high = 0.0, extent - MIN_VOLUME_WIDTH
        if not clear(high):
            continue
        for _ in range(FIT_STEPS):
            middle = (low + high) / 2
            low, high = (low, middle) if clear(middle) else (middle, high)
        if (final := pulled(round(high + 0.001, 3))) is not None:
            candidates.append(final)
    if not candidates:
        return None
    return max(candidates, key=lambda candidate: _measure(candidate, cap))


def mesh_proposals(points: np.ndarray, triangles: np.ndarray, bbox: BoundingBox, split: LinkSplit | None = None) -> list[Volume]:
    """Volumes of the mesh, or of the static mesh plus one capped pass per drawer link with the volumes carrying their link, each shrunk until it clears the whole mesh closed and, on a drawer, pulled out."""
    from arena_assets.utils.affordance import capped_at_link, place_volumes

    area = ((bbox.min_x, bbox.max_x), (bbox.min_y, bbox.max_y))
    if split is None:
        return place_volumes(points, triangles, area, bbox.min_z)
    candidates = list(place_volumes(*split[0], area, bbox.min_z))
    for link, (link_points, link_triangles) in split[1].items():
        floor = float(link_points[:, 2].min()) - DRAWER_FLOOR_MARGIN
        candidates.extend(attrs.evolve(capped_at_link(volume, link_points), link=link) for volume in place_volumes(link_points, link_triangles, None, floor))
    whole = whole_mesh(split)
    return [fitted for volume in candidates if (fitted := _shrunk(volume, whole)) is not None]


def kinds_of(path: Path) -> set[str]:
    """The kind:: tag values of a source annotation."""
    return set(_tags(path).get("kind", []))


def uses_of(path: Path) -> set[str]:
    """The hoi:: tag values of a source annotation."""
    return set(_tags(path).get("hoi", []))


def drop_reason(volume: Volume, kinds: Iterable[str], object_floor: float, uses: Iterable[str] = ()) -> str | None:
    """Why a proposed volume is not a place to set items down, None to keep it."""
    kinds = set(kinds)
    if set(uses) & LYING_USES:
        return "furniture to lie on"
    if kinds & HOT_KINDS:
        return "hot or wet surface"
    if kinds & SOFT_KINDS:
        return "soft goods"
    if kinds & HOUSING_KINDS and volume.open_top and volume.link is None:
        return "housing top of equipment"
    if volume.open_top:
        footprint = volume.footprint
        if footprint.area < MIN_TOP_AREA:
            return "top under 0.05 m2"
        room = footprint.buffer(-MIN_COMPARTMENT_WIDTH / 2, join_style="mitre").buffer(MIN_COMPARTMENT_WIDTH / 2, join_style="mitre").intersection(footprint)
        return "top with room for a 15 cm item on under half its area" if room.area < MIN_ROOM_SHARE * footprint.area else None
    floor, ceiling = volume.bbox[2]
    if volume.footprint.buffer(-MIN_COMPARTMENT_WIDTH / 2).is_empty:
        return "compartment under 15 cm a side"
    if ceiling - floor < MIN_HEADROOM:
        return "headroom under 15 cm"
    access = set(volume.access)
    if floor - object_floor < FLOOR_POCKET_HEIGHT and ceiling - floor < POCKET_HEADROOM and ({"-x", "+x"} <= access or {"-y", "+y"} <= access):
        return "pocket at the object floor open through"
    return None


def describe(entry: Mapping[str, typing.Any]) -> str:
    """One line naming a volume entry's shape and heights."""
    return ", ".join(f"{key} {entry[key]}" for key in ("bbox", "circle", "polygon", "z", "link") if key in entry)


def sort_volumes(volumes: Iterable[Volume], kinds: Iterable[str], object_floor: float, uses: Iterable[str] = ()) -> tuple[list[Volume], list[dict[str, typing.Any]]]:
    """The kept volumes and the dropped ones as their annotation entries with the reason."""
    kept, dropped = [], []
    for volume in volumes:
        reason = drop_reason(volume, kinds, object_floor, uses)
        if reason is None:
            kept.append(volume)
        else:
            dropped.append({**volume.unstructure(), "reason": reason})
    return kept, dropped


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
