import json
import struct

import pytest

from arena_assets.utils.collada import FaultKind, Look, collada_faults, glb_looks

INPUTS = {"VERTEX": 0, "NORMAL": 1, "TEXCOORD": 2}
PICTURE = Look("Oak", (1.0, 1.0, 1.0), picture=True)


def _dae(path, *, colors=(), diffuse='<texture texture="oak-sampler" texcoord="UVMap"/>', emission="0 0 0 1", picture="oak.png"):
    inputs = "".join(f'<input semantic="{semantic}" source="#{semantic}" offset="{offset}"/>' for semantic, offset in [*INPUTS.items(), *(("COLOR", offset) for offset in colors)])
    path.write_text(f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<library_images><image id="oak"><init_from>{picture}</init_from></image></library_images>
<library_effects><effect id="Oak-effect"><profile_COMMON><technique sid="common"><lambert>
<emission><color sid="emission">{emission}</color></emission><diffuse>{diffuse}</diffuse>
</lambert></technique></profile_COMMON></effect></library_effects>
<library_materials><material id="Oak-material" name="Oak"><instance_effect url="#Oak-effect"/></material></library_materials>
<library_geometries><geometry id="box-mesh" name="box"><mesh><triangles material="Oak-material" count="0">{inputs}<p></p></triangles></mesh></geometry></library_geometries>
<library_visual_scenes><visual_scene id="Scene"><node><instance_geometry url="#box-mesh"><bind_material><technique_common>
<instance_material symbol="Oak-material" target="#Oak-material"/></technique_common></bind_material></instance_geometry></node></visual_scene></library_visual_scenes>
</COLLADA>""")
    (path.parent / "oak.png").write_bytes(b"png")
    return path


def _kinds(path, *looks):
    return [fault.kind for fault in collada_faults(path, looks or None)]


@pytest.mark.parametrize(("colors", "faults"), [((), []), ((3,), []), ((3, 4), []), ((3, 3), [FaultKind.INDEX])])
def test_color_channels_sharing_an_index_column_are_a_fault(tmp_path, colors, faults):
    assert _kinds(_dae(tmp_path / "box.dae", colors=colors)) == faults


def test_a_model_like_its_source_has_no_fault(tmp_path):
    assert _kinds(_dae(tmp_path / "box.dae"), PICTURE) == []


def test_a_lost_picture_and_a_lost_color_are_faults(tmp_path):
    path = _dae(tmp_path / "box.dae", diffuse="<color>0.8 0.8 0.8 1</color>")
    assert _kinds(path, PICTURE) == [FaultKind.COLOR]
    assert _kinds(path, Look("Oak", (0.24, 0.24, 0.24))) == [FaultKind.COLOR]
    assert _kinds(path, Look("Oak", (0.8, 0.8, 0.8))) == []


def test_a_material_unknown_to_the_source_is_a_fault(tmp_path):
    assert _kinds(_dae(tmp_path / "box.dae"), Look("Pine", (1.0, 1.0, 1.0))) == [FaultKind.COLOR]


def test_a_glow_the_source_has_not_is_a_fault(tmp_path):
    path = _dae(tmp_path / "box.dae", emission="1 1 1 1")
    assert _kinds(path, PICTURE) == [FaultKind.GLOW]
    assert _kinds(path, Look("Oak", (1.0, 1.0, 1.0), picture=True, glow=(1.0, 1.0, 1.0))) == []


@pytest.mark.parametrize("picture", ["gone.png", "empty.png", ""])
def test_a_missing_or_empty_picture_is_a_fault(tmp_path, picture):
    (tmp_path / "empty.png").touch()
    assert _kinds(_dae(tmp_path / "box.dae", picture=picture)) == [FaultKind.PICTURE]


def _glb(path, *materials):
    document = json.dumps({"asset": {"version": "2.0"}, "materials": materials, "meshes": [{"primitives": [{"attributes": {}, "material": 0}]}]}).encode()
    document += b" " * (-len(document) % 4)
    path.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 20 + len(document), len(document), 0x4E4F534A) + document)
    return path


def test_the_looks_of_a_glb_are_those_its_meshes_use(tmp_path):
    unused = {"name": "Unused"}
    colored = {"name": "Grey", "pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.3, 0.4, 1.0]}, "emissiveFactor": [1.0, 0.5, 0.0], "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 4.0}}}
    assert glb_looks(_glb(tmp_path / "grey.glb", colored, unused)) == [Look("Grey", (0.2, 0.3, 0.4), glow=(1.0, 0.5, 0.0))]
    screen = {"name": "Screen", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}, "emissiveTexture": {"index": 1}, "emissiveFactor": [1.0, 1.0, 1.0]}
    assert glb_looks(_glb(tmp_path / "screen.glb", screen)) == [Look("Screen", (1.0, 1.0, 1.0), picture=True, lost=("glow picture",))]


def test_a_file_that_is_no_glb_is_refused(tmp_path):
    (tmp_path / "box.glb").write_bytes(b"solid box")
    with pytest.raises(ValueError, match="no .glb"):
        glb_looks(tmp_path / "box.glb")


def test_the_build_check_names_the_model_and_refuses_a_broken_mesh(tmp_path, caplog):
    from arena_assets.impl.build.ObjectDatabaseBuilder import check_collada

    _dae(tmp_path / "box.dae", emission="1 1 1 1")
    with caplog.at_level("WARNING"):
        check_collada(tmp_path, [Look("Oak", (1.0, 1.0, 1.0), picture=True, lost=("glow picture",))], "Object/box")
    assert "Object/box: a .dae cannot hold the glow picture of material Oak" in caplog.text
    assert "Object/box: box.dae: material Oak glows" in caplog.text
    _dae(tmp_path / "box.dae", colors=(3, 3))
    with pytest.raises(ValueError, match="box.dae: mesh box"):
        check_collada(tmp_path, [PICTURE], "Object/box")
