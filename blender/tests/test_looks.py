import re

import pytest

pytest.importorskip("bpy")

RED_TO_BLUE = ((1.0, 0.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0))
WHITE = ((1.0, 1.0, 1.0, 1.0),) * 2


def _picture(tmp_path, name):
    import bpy

    image = bpy.data.images.new(name, 4, 4)
    image.filepath_raw = str(tmp_path / f"{name}.png")
    image.file_format = "PNG"
    image.save()
    return image


def _material(name, *, color=(1.0, 1.0, 1.0, 1.0), picture=None, glow=None):
    import bpy

    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = color
    for image, socket in ((picture, "Base Color"), (glow, "Emission Color")):
        if image is not None:
            texture = nodes.new("ShaderNodeTexImage")
            texture.image = image
            links.new(texture.outputs["Color"], shader.inputs[socket])
    if glow is not None:
        shader.inputs["Emission Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        shader.inputs["Emission Strength"].default_value = 1.0
    return material


def _cube(material, *channels):
    import bpy

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
    mesh = bpy.context.active_object.data
    mesh.materials.append(material)
    for index, colors in enumerate(channels):
        channel = mesh.color_attributes.new(f"paint_{index}", "BYTE_COLOR", "CORNER")
        for corner, value in enumerate(channel.data):
            value.color = colors[corner % 2]
    return mesh


def _multiplied_by_paint(material, channel):
    """Multiply the flat base color of a material with a color channel, as the glTF importer wires it."""
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    paint = nodes.new("ShaderNodeVertexColor")
    paint.layer_name = channel
    mix = nodes.new("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    mix.inputs[6].default_value = shader.inputs["Base Color"].default_value
    links.new(paint.outputs["Color"], mix.inputs[7])
    links.new(mix.outputs[2], shader.inputs["Base Color"])


def _dae(converter, tmp_path):
    converter.save(str(tmp_path / "box.sdf"))
    return (tmp_path / "box.sdf" / "box.dae").read_text()


def _diffuse(dae):
    return [round(float(channel), 2) for channel in re.search(r'<color sid="diffuse">([^<]+)<', dae).group(1).split()]


def test_a_glb_with_two_white_and_random_color_channels_keeps_its_picture_and_no_channel(tmp_path):
    import bpy

    from arena_assets_blender.converter import ModelConverter

    with ModelConverter():
        _cube(_material("Cardboard", picture=_picture(tmp_path, "cardboard")), WHITE, RED_TO_BLUE)
        bpy.ops.export_scene.gltf(filepath=str(tmp_path / "box.glb"), export_vertex_color="ACTIVE", export_all_vertex_colors=True)
    with ModelConverter() as converter:
        bpy.ops.import_scene.gltf(filepath=str(tmp_path / "box.glb"))
        assert [len(mesh.color_attributes) for mesh in bpy.data.meshes] == [2]
    with ModelConverter() as converter:
        converter.load(str(tmp_path / "box.glb"))
        (look,) = converter.looks()
        dae = _dae(converter, tmp_path)

    assert (look.name, look.picture, look.lost) == ("Cardboard", True, ())
    assert 'semantic="COLOR"' not in dae
    assert re.search(r"<diffuse>\s*<texture ", dae)


def test_a_uniform_channel_folds_into_the_base_color(tmp_path):
    from arena_assets_blender.converter import ModelConverter
    from arena_assets_blender.looks import simplify_colors

    with ModelConverter() as converter:
        material = _material("Plastic", color=(0.4, 0.8, 0.2, 1.0))
        _cube(material, ((1.0, 0.0, 1.0, 1.0),) * 2)
        _multiplied_by_paint(material, "paint_0")
        simplify_colors()
        dae = _dae(converter, tmp_path)

    assert 'semantic="COLOR"' not in dae
    assert _diffuse(dae) == [0.4, 0.0, 0.2, 1.0]


def test_a_painted_material_keeps_its_one_channel_and_shows_the_mean_color(tmp_path):
    from arena_assets_blender.converter import ModelConverter
    from arena_assets_blender.looks import simplify_colors

    with ModelConverter() as converter:
        material = _material("Toy")
        mesh = _cube(material, WHITE, RED_TO_BLUE, WHITE)
        _multiplied_by_paint(material, "paint_1")
        simplify_colors()
        assert [channel.name for channel in mesh.color_attributes] == ["paint_1"]
        (look,) = converter.looks()
        dae = _dae(converter, tmp_path)
        assert material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].is_linked

    assert look.lost == ("vertex paint",)
    assert dae.count('semantic="COLOR"') == 1
    assert _diffuse(dae) == [0.5, 0.0, 0.5, 1.0]


def test_two_painted_materials_of_one_mesh_share_one_channel():
    import bpy

    from arena_assets_blender.converter import ModelConverter
    from arena_assets_blender.looks import simplify_colors

    with ModelConverter() as converter:
        first, second = _material("First"), _material("Second")
        mesh = _cube(first, RED_TO_BLUE, RED_TO_BLUE)
        mesh.materials.append(second)
        _multiplied_by_paint(first, "paint_0")
        _multiplied_by_paint(second, "paint_1")
        simplify_colors()
        assert [channel.name for channel in mesh.color_attributes] == ["paint_0"]
        assert not bpy.data.materials["Second"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].is_linked
    assert "Second reads a second vertex color channel" in converter.stdout


def test_a_tinted_picture_stays_a_picture_in_the_dae(tmp_path):
    from arena_assets_blender.converter import ModelConverter

    with ModelConverter() as converter:
        picture = _picture(tmp_path, "wood")
        material = _material("Wood", color=(0.5, 0.5, 0.5, 1.0))
        _cube(material)
        nodes, links = material.node_tree.nodes, material.node_tree.links
        texture, mix = nodes.new("ShaderNodeTexImage"), nodes.new("ShaderNodeMix")
        texture.image = picture
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs[0].default_value = 1.0
        mix.inputs[7].default_value = (0.5, 0.5, 0.5, 1.0)
        links.new(texture.outputs["Color"], mix.inputs[6])
        links.new(mix.outputs[2], nodes["Principled BSDF"].inputs["Base Color"])
        (look,) = converter.looks()
        dae = _dae(converter, tmp_path)

    assert look.lost == ("tint of the picture",)
    assert re.search(r"<diffuse>\s*<texture ", dae)


def test_a_glow_picture_beside_a_base_picture_leaves_no_glow_in_the_dae(tmp_path):
    from arena_assets_blender.converter import ModelConverter

    with ModelConverter() as converter:
        material = _material("Screen", picture=_picture(tmp_path, "keys"), glow=_picture(tmp_path, "display"))
        _cube(material)
        (look,) = converter.looks()
        dae = _dae(converter, tmp_path)
        emission = material.node_tree.nodes["Principled BSDF"].inputs["Emission Color"]
        assert emission.is_linked
        assert tuple(emission.default_value) == (1.0, 1.0, 1.0, 1.0)

    assert (look.glow, look.lost) == ((0.0, 0.0, 0.0), ("glow picture",))
    assert re.search(r'<color sid="emission">0 0 0 1</color>', dae)
    assert "keys.png" in dae
