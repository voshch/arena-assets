import re

import pytest


def _emission_textured_cube(tmp_path):
    import bpy

    image = bpy.data.images.new("shaded", 4, 4)
    image.filepath_raw = str(tmp_path / "shaded.png")
    image.file_format = "PNG"
    image.save()
    material = bpy.data.materials.new("CustomMaterial")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    principled = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    principled.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    material.node_tree.links.new(texture.outputs["Color"], principled.inputs["Emission Color"])
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
    bpy.context.active_object.data.materials.append(material)
    return principled


def test_an_image_on_the_emission_only_is_the_dae_diffuse_texture(tmp_path):
    pytest.importorskip("bpy")
    from arena_assets_blender.converter import ModelConverter

    with ModelConverter() as model_converter:
        _emission_textured_cube(tmp_path)
        model_converter.save(str(tmp_path / "box.sdf"))

    dae = (tmp_path / "box.sdf" / "box.dae").read_text()
    lambert = re.search(r"<lambert>.*?</lambert>", dae, re.S).group(0)
    assert re.search(r"<diffuse>\s*<texture ", lambert)
    assert re.search(r'<color sid="emission">0 0 0 1</color>', lambert)
    assert re.search(r"<image [^>]*>\s*<init_from>shaded.png</init_from>", dae)
    assert (tmp_path / "box.sdf" / "shaded.png").is_file()


def test_the_material_keeps_its_emission_image_after_the_dae_export(tmp_path):
    pytest.importorskip("bpy")
    from arena_assets_blender.converter import ModelConverter

    with ModelConverter() as model_converter:
        principled = _emission_textured_cube(tmp_path)
        model_converter.save(str(tmp_path / "box.sdf"))
        assert principled.inputs["Emission Color"].is_linked
        assert not principled.inputs["Base Color"].is_linked
        assert tuple(principled.inputs["Base Color"].default_value) == (0.0, 0.0, 0.0, 1.0)
