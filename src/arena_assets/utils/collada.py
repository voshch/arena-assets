"""Faults of a .dae model file that a simulator draws wrong without an error."""

from __future__ import annotations

import enum
import json
import struct
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import unquote

import attrs

Color = tuple[float, float, float]
_NS = "{http://www.collada.org/2005/11/COLLADASchema}"
_COUNTED = ("VERTEX", "NORMAL", "TEXCOORD")
_CLOSE = 0.02
_BLACK: Color = (0.0, 0.0, 0.0)


class FaultKind(enum.StrEnum):
    INDEX = "index"
    COLOR = "color"
    GLOW = "glow"
    PICTURE = "picture"


@attrs.frozen
class Fault:
    kind: FaultKind
    text: str

    def __str__(self) -> str:
        return self.text


def _color(value: Iterable[float]) -> Color:
    red, green, blue = [float(channel) for channel in value][:3]
    return (red, green, blue)


@attrs.frozen
class Look:
    """What a source material shows, `color` None where it is unknown, `lost` what a .dae cannot hold of it."""

    name: str
    color: Color | None = attrs.field(converter=attrs.converters.optional(_color))
    picture: bool = False
    glow: Color = attrs.field(default=_BLACK, converter=_color)
    lost: tuple[str, ...] = attrs.field(default=(), converter=tuple)


def glb_looks(path: Path) -> list[Look]:
    """Looks of the materials the meshes of a .glb use."""
    data = path.read_bytes()
    if data[:4] != b"glTF":
        raise ValueError(f"{path} is no .glb file")
    (length,) = struct.unpack("<I", data[12:16])
    document = json.loads(data[20 : 20 + length])
    used = sorted({primitive["material"] for mesh in document["meshes"] for primitive in mesh["primitives"] if "material" in primitive})
    looks = []
    for index in used:
        material = document["materials"][index]
        surface = material.get("pbrMetallicRoughness", {})
        picture = "emissiveTexture" in material
        strength = material.get("extensions", {}).get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0)
        glow = [0.0 if picture else channel * strength for channel in material.get("emissiveFactor", _BLACK)]
        looks.append(
            Look(
                name=material.get("name", f"Material_{index}"),
                color=surface.get("baseColorFactor", (1.0, 1.0, 1.0)),
                picture="baseColorTexture" in surface,
                glow=[channel / max(1.0, *glow) for channel in glow],
                lost=("glow picture",) if picture else (),
            )
        )
    return looks


def _misread(primitive: ET.Element) -> bool:
    """True when Gazebo's loader counts other index columns than the triangles have."""
    inputs = [(element.get("semantic"), int(element.get("offset", "0"))) for element in primitive.findall(f"{_NS}input")]
    if not inputs:
        return False
    counted = sum(len({offset for semantic, offset in inputs if semantic == name}) for name in _COUNTED) + sum(semantic not in _COUNTED for semantic, _ in inputs)
    return counted != max(offset for _, offset in inputs) + 1


def _shown(effect: ET.Element, channel: str) -> Color | str | None:
    """Color of a channel of an effect, the id of the picture it takes, None without either."""
    found = effect.find(f".//{_NS}{channel}")
    if found is None:
        return None
    if (texture := found.find(f"{_NS}texture")) is not None:
        return texture.get("texture", "")
    color = found.findtext(f"{_NS}color")
    return None if color is None else _color(float(value) for value in color.split())


def _near(first: Color, second: Color) -> bool:
    return all(abs(a - b) <= _CLOSE for a, b in zip(first, second, strict=True))


def _written(color: Color) -> str:
    return " ".join(f"{channel:.2f}" for channel in color)


def _look_faults(name: str, effect: ET.Element, look: Look) -> list[Fault]:
    faults = []
    diffuse, emission = _shown(effect, "diffuse"), _shown(effect, "emission")
    if look.picture and not isinstance(diffuse, str):
        faults.append(Fault(FaultKind.COLOR, f"material {name} lost its picture"))
    elif look.color is None:
        faults.append(Fault(FaultKind.COLOR, f"material {name} has a base color that a .dae cannot hold"))
    elif not look.picture and not (isinstance(diffuse, tuple) and _near(diffuse, look.color)):
        faults.append(Fault(FaultKind.COLOR, f"material {name} is {_written(diffuse) if isinstance(diffuse, tuple) else 'not'} colored, its source {_written(look.color)}"))
    if isinstance(emission, tuple) and max(emission) > _CLOSE and not _near(emission, look.glow):
        faults.append(Fault(FaultKind.GLOW, f"material {name} glows {_written(emission)}, its source {_written(look.glow)}"))
    return faults


def collada_faults(path: Path, looks: Iterable[Look] | None = None) -> list[Fault]:
    """Faults of a .dae: triangles Gazebo misreads, missing pictures and, against the looks of its source, lost colors and a glow the source has not."""
    root = ET.parse(path).getroot()
    faults = []
    for geometry in root.iter(f"{_NS}geometry"):
        if any(_misread(primitive) for tag in ("triangles", "polylist") for primitive in geometry.iter(f"{_NS}{tag}")):
            faults.append(Fault(FaultKind.INDEX, f"mesh {geometry.get('name') or geometry.get('id')} has two inputs in one index column, Gazebo draws it broken"))
    for image in root.iter(f"{_NS}image"):
        picture = unquote((image.findtext(f"{_NS}init_from") or "").strip()).removeprefix("file://")
        file = path.parent / picture
        if not picture or not file.is_file() or not file.stat().st_size:
            faults.append(Fault(FaultKind.PICTURE, f"picture {picture or image.get('id')} is missing or empty"))
    if looks is None:
        return faults
    known = {look.name: look for look in looks}
    effects = {effect.get("id"): effect for effect in root.iter(f"{_NS}effect")}
    used = {element.get("target", "")[1:] for element in root.iter(f"{_NS}instance_material")}
    for material in root.iter(f"{_NS}material"):
        if material.get("id") not in used:
            continue
        name = material.get("name") or material.get("id", "")
        instance = material.find(f"{_NS}instance_effect")
        effect = effects.get(instance.get("url", "")[1:]) if instance is not None else None
        if effect is None or name not in known:
            faults.append(Fault(FaultKind.COLOR, f"material {name} is {'empty' if effect is None else 'not in the source'}"))
            continue
        faults += _look_faults(name, effect, known[name])
    return faults
