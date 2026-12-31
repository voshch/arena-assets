import pytest

pytest.importorskip("bpy")

BEAM = (9.0, 0.2, 0.3)


def _beam_file(path):
    import bpy

    from arena_assets_blender.converter import ModelConverter

    with ModelConverter():
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, BEAM[2] / 2))
        beam = bpy.context.active_object
        beam.scale = BEAM
        bpy.ops.object.transform_apply(scale=True)
        if path.suffix == ".usda":
            bpy.ops.wm.usd_export(filepath=str(path), convert_scene_units="CENTIMETERS")
            assert "metersPerUnit = 0.01" in path.read_text()
        elif path.suffix == ".fbx":
            bpy.ops.export_scene.fbx(filepath=str(path))
        elif path.suffix == ".glb":
            bpy.ops.export_scene.gltf(filepath=str(path))
        elif path.suffix == ".dae":
            bpy.ops.wm.collada_export(filepath=str(path))
            path.write_text(path.read_text().replace('meter="1"', 'meter="0.5"'))
            assert 'meter="0.5"' in path.read_text()
        else:
            bpy.ops.wm.obj_export(filepath=str(path))
    return path


@pytest.mark.parametrize(("name", "scale"), [("beam.usda", 1.0), ("beam.fbx", 1.0), ("beam.glb", 1.0), ("beam.obj", 1.0), ("beam.dae", 0.5)])
def test_a_beam_over_5_m_keeps_the_size_its_file_states(tmp_path, name, scale):
    from arena_assets_blender.converter import ModelConverter

    path = _beam_file(tmp_path / name)
    with ModelConverter() as converter:
        converter.load(str(path))
        converter.rectify()
        size = [high - low for low, high in converter.bounding_box()]
    assert size == pytest.approx([side * scale for side in BEAM], abs=1e-3)
