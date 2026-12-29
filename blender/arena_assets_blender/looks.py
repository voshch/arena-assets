"""Material looks a plain file format can hold: base colors without node graphs, vertex color channels only where a material reads them."""

from __future__ import annotations

import contextlib
import dataclasses
import typing

import bpy
import numpy as np

Color = tuple[float, float, float]
WHITE: Color = (1.0, 1.0, 1.0)
_UNIFORM = 2 / 255


@dataclasses.dataclass(frozen=True)
class SourceLook:
    """What a material shows, `color` None where its node graph cannot be read, `lost` what a .dae cannot hold of it."""

    name: str
    color: Color | None
    picture: bool
    glow: Color
    lost: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class _Base:
    color: Color
    image: bpy.types.NodeSocket | None = None
    painted: bool = False


def shader_of(material: bpy.types.Material) -> bpy.types.Node | None:
    if not material.use_nodes or material.node_tree is None:
        return None
    return next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)


def _rgb(value: typing.Iterable[float]) -> Color:
    red, green, blue = [float(channel) for channel in value][:3]
    return (red, green, blue)


def _channel(node: bpy.types.Node, mesh: bpy.types.Mesh) -> bpy.types.Attribute | None:
    """The vertex color channel of mesh that node reads."""
    if node.type == "VERTEX_COLOR":
        name = node.layer_name
    elif node.type == "ATTRIBUTE" and node.attribute_type == "GEOMETRY":
        name = node.attribute_name
        if not name:
            return None
    else:
        return None
    if name:
        return mesh.color_attributes.get(name)
    index = mesh.color_attributes.render_color_index
    return mesh.color_attributes[index] if 0 <= index < len(mesh.color_attributes) else None


def _colors(channel: bpy.types.Attribute) -> np.ndarray:
    values = np.empty(len(channel.data) * 4, dtype=np.float32)
    channel.data.foreach_get("color", values)
    return values.reshape(-1, 4)[:, :3]


def _meshes(material: bpy.types.Material) -> list[bpy.types.Mesh]:
    objects = [obj for obj in bpy.data.objects if obj.type == "MESH" and any(slot.material == material for slot in obj.material_slots)]
    return list({obj.data.name: obj.data for obj in objects}.values())


def _painted(material: bpy.types.Material, node: bpy.types.Node) -> np.ndarray:
    found = [_colors(channel) for mesh in _meshes(material) if (channel := _channel(node, mesh)) is not None]
    return np.concatenate([np.empty((0, 3), dtype=np.float32), *found])


def _mean(colors: np.ndarray) -> Color:
    return _rgb(colors.mean(axis=0)) if len(colors) else WHITE


def _multiplied(node: bpy.types.Node) -> tuple[bpy.types.NodeSocket, bpy.types.NodeSocket] | None:
    """The two color inputs of a node that multiplies them in full."""
    if node.type == "MIX" and node.data_type == "RGBA":
        factor, first, second = node.inputs[0], node.inputs[6], node.inputs[7]
    elif node.type == "MIX_RGB":
        factor, first, second = node.inputs[0], node.inputs[1], node.inputs[2]
    else:
        return None
    if node.blend_type != "MULTIPLY" or factor.is_linked or factor.default_value != 1.0:
        return None
    return first, second


def _base(material: bpy.types.Material, socket: bpy.types.NodeSocket) -> _Base | None:
    """Color, image and vertex paint a color input comes from, None for a graph beyond products of them."""
    if not socket.is_linked:
        return _Base(_rgb(socket.default_value))
    node = socket.links[0].from_node
    if node.type == "TEX_IMAGE":
        return _Base(WHITE, socket.links[0].from_socket)
    if node.type == "RGB":
        return _Base(_rgb(node.outputs[0].default_value))
    if node.type in ("VERTEX_COLOR", "ATTRIBUTE") and len(colors := _painted(material, node)):
        return _Base(_mean(colors), painted=True)
    if (inputs := _multiplied(node)) is None:
        return None
    first, second = _base(material, inputs[0]), _base(material, inputs[1])
    if first is None or second is None or (first.image is not None and second.image is not None):
        return None
    red, green, blue = (a * b for a, b in zip(first.color, second.color, strict=True))
    return _Base((red, green, blue), first.image or second.image, first.painted or second.painted)


def _white(color: Color) -> bool:
    return min(color) >= 1.0 - _UNIFORM


def _bind(material: bpy.types.Material, socket: bpy.types.NodeSocket, base: _Base) -> None:
    """Feed a color input its image, or its flat color without one."""
    links = material.node_tree.links
    for link in socket.links:
        links.remove(link)
    if base.image is not None:
        links.new(base.image, socket)
    else:
        socket.default_value = (*base.color, 1.0)


def _fold(material: bpy.types.Material, node: bpy.types.Node, color: Color) -> None:
    """Replace what a color channel node feeds with one color."""
    for output in node.outputs:
        for link in tuple(output.links):
            socket = link.to_socket
            material.node_tree.links.remove(link)
            if socket.type == "RGBA":
                socket.default_value = (*color, 1.0)
    material.node_tree.nodes.remove(node)


def _readers(material: bpy.types.Material) -> list[bpy.types.Node]:
    if not material.use_nodes or material.node_tree is None:
        return []
    nodes = [node for node in material.node_tree.nodes if node.type in ("VERTEX_COLOR", "ATTRIBUTE")]
    return [node for node in nodes if node.outputs["Color"].is_linked and any(_channel(node, mesh) is not None for mesh in _meshes(material))]


def simplify_colors() -> None:
    """Fold uniform vertex colors into their materials, bind plain base colors directly and leave each mesh at most the one color channel a material still reads."""
    kept: dict[str, str] = {}
    for material in bpy.data.materials:
        for node in _readers(material):
            colors = _painted(material, node)
            channels = {mesh.name: channel.name for mesh in _meshes(material) if (channel := _channel(node, mesh)) is not None}
            if np.ptp(colors, axis=0).max() <= _UNIFORM:
                _fold(material, node, _mean(colors))
            elif all(kept.get(mesh, channel) == channel for mesh, channel in channels.items()):
                kept.update(channels)
            else:
                print(f"Warning: material {material.name} reads a second vertex color channel, it keeps the mean color of it")
                _fold(material, node, _mean(colors))
        shader = shader_of(material)
        if shader is None or not (socket := shader.inputs["Base Color"]).is_linked:
            continue
        base = _base(material, socket)
        if base is not None and not base.painted and (base.image is None or _white(base.color)):
            _bind(material, socket, base)
    for mesh in bpy.data.meshes:
        channels = mesh.color_attributes
        keep = kept.get(mesh.name)
        if keep is None and len(channels) and not any(mesh.materials):
            keep = channels[max(channels.render_color_index, 0)].name
        for name in [channel.name for channel in channels if channel.name != keep]:
            channels.remove(channels[name])


def source_looks(names: typing.Iterable[str]) -> list[SourceLook]:
    """Looks of the named materials as a .dae should show them."""
    looks = []
    for name in names:
        material = bpy.data.materials[name]
        shader = shader_of(material)
        if shader is None:
            looks.append(SourceLook(name, None, False, (0.0, 0.0, 0.0), ()))
            continue
        lost = []
        emission, strength = shader.inputs["Emission Color"], shader.inputs["Emission Strength"]
        base = _base(material, shader.inputs["Base Color"])
        moved = _emission_image(shader) is not None
        glow = _rgb(emission.default_value)
        if emission.is_linked:
            glow = (0.0, 0.0, 0.0)
            if not moved and (strength.is_linked or strength.default_value > 0.0):
                lost.append("glow picture")
        elif not strength.is_linked:
            glow = _rgb(channel * strength.default_value for channel in glow)
        glow = _rgb(channel / max(1.0, *glow) for channel in glow)
        if base is not None and base.image is not None and not _white(base.color):
            lost.append("tint of the picture")
        elif base is not None and base.painted:
            lost.append("vertex paint")
        looks.append(SourceLook(name, None if base is None else base.color, moved or (base is not None and base.image is not None), glow, tuple(lost)))
    return looks


def _emission_image(shader: bpy.types.Node) -> bpy.types.NodeSocket | None:
    """The image that alone gives a material its look, through the emission."""
    emission = shader.inputs["Emission Color"]
    if shader.inputs["Base Color"].is_linked or not emission.is_linked or emission.links[0].from_node.type != "TEX_IMAGE":
        return None
    return emission.links[0].from_socket


@contextlib.contextmanager
def collada_looks() -> typing.Iterator[None]:
    """Bind each base color as one image or one color and clear every emission that is no plain color for a block, since COLLADA writes neither node graphs nor emission images."""
    changed = []
    for material in bpy.data.materials:
        shader = shader_of(material)
        if shader is None:
            continue
        sockets = base, emission = shader.inputs["Base Color"], shader.inputs["Emission Color"]
        found = _base(material, base)
        image = _emission_image(shader)
        changed.append((material, [(socket, socket.links[0].from_socket if socket.is_linked else None, tuple(socket.default_value)) for socket in sockets]))
        if image is not None:
            _bind(material, base, _Base(WHITE, image))
        elif found is not None and base.is_linked:
            _bind(material, base, found)
        if emission.is_linked:
            _bind(material, emission, _Base((0.0, 0.0, 0.0)))
    try:
        yield
    finally:
        for material, sockets in changed:
            for socket, source, value in sockets:
                for link in socket.links:
                    material.node_tree.links.remove(link)
                socket.default_value = value
                if source is not None:
                    material.node_tree.links.new(source, socket)
