import importlib.util
import logging

import numpy as np
import pytest
import yaml
from test_articulation_build import ARTICULATION, _write_cabinet
from test_seat_height import legs, mesh

from arena_assets.impl import ANNOTATION_NAME, converter
from arena_assets.impl.articulation import drawer_links, drawer_meshes, drawer_travel, link_mesh, moving_links, static_mesh, structure_articulation, urdf_mesh
from arena_assets.impl.build.ObjectDatabaseBuilder import ObjectAnnotation, carry_volumes, link_meshes, place_volume_list
from arena_assets.utils.geom import BoundingBox

pytestmark = pytest.mark.skipif(importlib.util.find_spec("arena_simulation_setup") is None, reason="arena_simulation_setup comes with the Arena workspace")

TABLE = mesh((-0.6, 0.6, -0.35, 0.35, 0.70, 0.75), *legs(-0.6, 0.6, -0.35, 0.35, 0.70))
TABLE_BBOX = BoundingBox(((-0.6, 0.6), (-0.35, 0.35), (0.0, 0.75)))
SHELF = mesh((-0.5, 0.5, -0.2, 0.2, 0.0, 0.05), (-0.5, 0.5, -0.2, 0.2, 0.40, 0.45), (-0.5, 0.5, -0.2, 0.2, 0.80, 0.85))
SHELF_BBOX = BoundingBox(((-0.5, 0.5), (-0.2, 0.2), (0.0, 0.85)))


def volume(value: dict):
    from arena_simulation_setup.utils.affordance import Volume

    return Volume.parse(value)


def test_a_two_side_bbox_expands_into_the_three_side_volumes_found_in_its_area():
    placed = place_volume_list([volume({"bbox": [[-0.5, 0.5], [-0.2, 0.2]], "yaw": "-y"})], {None: SHELF}, SHELF_BBOX, recompute=False, label="shelf")
    assert [item.bbox[2][0] for item in placed] == pytest.approx([0.05, 0.45, 0.85])
    assert [item.open_top for item in placed] == [False, False, True]
    for item in placed:
        assert item.bbox[0] == pytest.approx([-0.5, 0.5], abs=0.01)
        assert item.bbox[1] == pytest.approx([-0.2, 0.2], abs=0.01)
        assert item.facing.serialize() == "-y"
        assert item.access == ("-x", "+x", "-y", "+y")
    assert [item.bbox[2][1] for item in placed[:2]] == pytest.approx([0.4, 0.8])


def test_an_area_around_one_board_yields_only_that_board():
    (placed,) = place_volume_list([volume({"bbox": [[-0.3, 0.3], [-0.2, 0.2]]})], {None: TABLE}, TABLE_BBOX, recompute=False, label="table")
    assert placed.bbox[2][0] == pytest.approx(0.75)
    assert placed.open_top


def test_a_three_side_bbox_is_kept_and_warns_when_its_floor_is_off_the_proposed_one(caplog):
    hand = volume({"bbox": [[-0.5, 0.5], [-0.2, 0.2], [0.5, 0.8]]})
    with caplog.at_level(logging.WARNING):
        assert place_volume_list([hand], {None: SHELF}, SHELF_BBOX, recompute=False, label="shelf") == [hand]
    assert "floor 0.500 m is 0.050 m from the nearest proposed floor" in caplog.text


def test_a_three_side_bbox_on_a_proposed_floor_stays_silent(caplog):
    hand = volume({"bbox": [[-0.5, 0.5], [-0.2, 0.2], [0.45, 0.8]]})
    with caplog.at_level(logging.WARNING):
        assert place_volume_list([hand], {None: SHELF}, SHELF_BBOX, recompute=False, label="shelf") == [hand]
    assert caplog.text == ""


def test_recomputing_replaces_a_hand_floor_with_the_mesh_floors():
    hand = volume({"bbox": [[-0.5, 0.5], [-0.2, 0.2], [0.5, 0.8]]})
    placed = place_volume_list([hand], {None: SHELF}, SHELF_BBOX, recompute=True, label="shelf")
    assert [item.bbox[2][0] for item in placed] == pytest.approx([0.05, 0.45, 0.85])


def test_an_area_without_support_stays_unplaced_and_warns(caplog):
    area = volume({"bbox": [[2.0, 3.0], [2.0, 3.0]]})
    with caplog.at_level(logging.WARNING):
        assert place_volume_list([area], {None: TABLE}, TABLE_BBOX, recompute=False, label="table") == [area]
    assert "has no horizontal support under its bbox" in caplog.text


def test_a_link_volume_waits_for_its_link_mesh():
    link = volume({"bbox": [[-0.5, 0.5], [-0.2, 0.2]], "link": "drawer"})
    assert place_volume_list([link], {None: SHELF}, SHELF_BBOX, recompute=False, label="cabinet") == [link]
    placed = place_volume_list([link], {"drawer": SHELF}, SHELF_BBOX, recompute=False, label="cabinet")
    assert [item.link for item in placed] == ["drawer"] * 3


def test_carry_gives_a_two_side_area_the_volumes_an_earlier_build_found_in_it():
    built = [volume({"bbox": [[-0.5, 0.5], [-0.2, 0.2], [0.05, 0.4]]}), volume({"bbox": [[-0.5, 0.5], [-0.2, 0.2], [0.85, None]]}), volume({"bbox": [[1.0, 2.0], [0.0, 0.5], [0.3, None]]})]
    source = [volume({"bbox": [[-0.6, 0.6], [-0.3, 0.3]], "yaw": "+x"}), volume({"bbox": [[3.0, 4.0], [0.0, 0.5]]})]
    carried = carry_volumes(source, built)
    assert [item.bbox for item in carried[:2]] == [built[0].bbox, built[1].bbox]
    assert [item.facing.serialize() for item in carried[:2]] == ["+x", "+x"]
    assert carried[2] is source[1]


def test_carry_keeps_a_source_volume_with_its_own_heights_and_respects_links():
    own = volume({"bbox": [[-0.5, 0.5], [-0.2, 0.2], [0.1, 0.4]]})
    drawer = volume({"bbox": [[-0.5, 0.5], [-0.2, 0.2]], "link": "drawer"})
    built = [volume({"bbox": [[-0.5, 0.5], [-0.2, 0.2], [0.05, 0.4]]})]
    assert carry_volumes([own, drawer], built) == [own, drawer]


def test_link_mesh_stands_the_exported_obj_up_in_the_model_frame(tmp_path):
    model_points = np.array([[0.1, 0.2, 0.3], [0.9, 0.2, 0.3], [0.1, 0.8, 0.3], [0.1, 0.2, 0.6]])
    path = tmp_path / "links" / "drawer" / "drawer.obj" / "drawer.obj"
    path.parent.mkdir(parents=True)
    lines = [f"v {x} {z} {-y}" for x, y, z in model_points] + ["f 1 2 3", "f 1 2 4"]
    path.write_text("\n".join(lines) + "\n")
    points, triangles = link_mesh(tmp_path, "drawer")
    np.testing.assert_allclose(points, model_points, atol=1e-9)
    assert triangles.tolist() == [[0, 1, 2], [0, 1, 3]]
    assert link_mesh(tmp_path, "door") is None


def test_link_meshes_warns_about_a_link_without_an_exported_mesh(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        assert link_meshes(tmp_path, [volume({"bbox": [[0.0, 1.0], [0.0, 1.0]], "link": "drawer"})], "cabinet") == {}
    assert "no exported mesh for link drawer" in caplog.text


def test_place_annotation_round_trips_with_an_open_ceiling():
    source = {"name": "Table", "path": "Object/Table", "affordances": {"place": [{"bbox": [[-0.55, 0.55], [-0.35, 0.35], [0.74, None]]}, {"bbox": [[-0.38, 0.38], [-0.15, 0.15]], "yaw": "+x"}]}}
    annotation = converter.structure(source, ObjectAnnotation)
    assert annotation.affordances.place[0].open_top
    assert converter.unstructure(annotation)["affordances"] == source["affordances"]
    assert ObjectAnnotation.from_metadata(annotation.as_metadata).affordances == annotation.affordances


def test_a_link_volume_needs_an_articulation_with_that_link():
    raw = {"name": "Cabinet", "path": "Object/Cabinet", "affordances": {"place": [{"bbox": [[0.0, 0.4], [0.0, 0.4]], "link": "drawer"}]}}
    with pytest.raises(ValueError, match="names link 'drawer', the asset has no articulation"):
        converter.structure(raw, ObjectAnnotation)
    with pytest.raises(ValueError, match="names link 'tray', the asset has links"):
        converter.structure({**raw, "affordances": {"place": [{"bbox": [[0.0, 0.4], [0.0, 0.4]], "link": "tray"}]}, "articulation": ARTICULATION}, ObjectAnnotation)
    assert converter.structure({**raw, "articulation": ARTICULATION}, ObjectAnnotation).affordances.place[0].link == "drawer"


def test_a_place_volume_overlapping_a_sit_slot_is_rejected():
    raw = {"name": "Bench", "path": "Object/Bench", "affordances": {"sit": [{"bbox": [[0.0, 0.5], [0.0, 0.5]], "yaw": "-y"}], "place": [{"bbox": [[0.2, 0.6], [0.2, 0.6]]}]}}
    with pytest.raises(ValueError, match="place volume 0 overlaps sit slot 0"):
        converter.structure(raw, ObjectAnnotation)


def test_query_affordance_does_not_return_volumes_as_slots():
    annotation = converter.structure({"name": "Table", "path": "Object/Table", "affordances": {"place": [{"bbox": [[0.0, 0.4], [0.0, 0.4]]}]}}, ObjectAnnotation)
    with pytest.raises(KeyError, match="volumes are not slots"):
        annotation.query_affordance("place")
    with pytest.raises(KeyError, match="has no sit affordance, it has: place"):
        annotation.query_affordance("sit")
    assert annotation.affordance_slots() == []


def _build(blender, tmp_path, annotation, writer):
    from arena_assets.impl import AssetType
    from arena_assets.impl.build import DatabaseBuilder

    source = tmp_path / "input" / "Object" / "cabinet"
    writer(source)
    (source / ANNOTATION_NAME).write_text(yaml.safe_dump(annotation))
    builder = DatabaseBuilder.Builder(AssetType.OBJECT)(input_path=tmp_path / "input", output_path=tmp_path / "output")
    builder.enable("formats", "usdz,sdf")
    builder.build()
    return tmp_path / "output" / "Object" / "cabinet"


def _box_usda(extents):
    from test_articulation_build import _mesh

    return "#usda 1.0\n(\ndefaultPrim = \"Root\"\nmetersPerUnit = 1\nupAxis = \"Z\"\n)\ndef Xform \"Root\"\n{\n" + "".join(_mesh(f"part{index}", box) for index, box in enumerate(extents)) + "}\n"


def _write_table(directory):
    directory.mkdir(parents=True)
    parts = [((-0.6, 0.6), (-0.35, 0.35), (0.70, 0.75))] + [((x, x + 0.04), (y, y + 0.04), (0.0, 0.70)) for x in (-0.6, 0.56) for y in (-0.35, 0.31)]
    (directory / "cabinet.usda").write_text(_box_usda(parts))


def test_build_expands_a_two_side_bbox_and_a_refresh_carries_or_recomputes_it(blender, tmp_path):
    from arena_assets.impl import AssetType
    from arena_assets.impl.build import DatabaseBuilder, OverwriteMode

    dest = _build(blender, tmp_path, {"desc": "table", "affordances": {"place": [{"bbox": [[-0.6, 0.6], [-0.35, 0.35]]}]}}, _write_table)
    place = yaml.safe_load((dest / ANNOTATION_NAME).read_text())["affordances"]["place"]
    assert len(place) == 1
    assert place[0]["bbox"][2][0] == pytest.approx(0.75, abs=0.01)
    assert place[0]["bbox"][2][1] is None
    built = yaml.safe_load((dest / ANNOTATION_NAME).read_text())
    built["affordances"]["place"][0]["bbox"][2] = [0.8, None]
    (dest / ANNOTATION_NAME).write_text(yaml.safe_dump(built))
    DatabaseBuilder.Builder(AssetType.OBJECT)(input_path=tmp_path / "input", output_path=tmp_path / "output", overwrite=OverwriteMode.ANNOTATIONS_ONLY).build()
    assert yaml.safe_load((dest / ANNOTATION_NAME).read_text())["affordances"]["place"][0]["bbox"][2] == [0.8, None]
    refresh = DatabaseBuilder.Builder(AssetType.OBJECT)(input_path=tmp_path / "input", output_path=tmp_path / "output", overwrite=OverwriteMode.ANNOTATIONS_ONLY)
    refresh.enable("recompute-affordances")
    refresh.build()
    assert yaml.safe_load((dest / ANNOTATION_NAME).read_text())["affordances"]["place"][0]["bbox"][2][0] == pytest.approx(0.75, abs=0.01)


def test_build_places_a_link_volume_on_the_link_mesh_in_the_model_frame(blender, tmp_path):
    annotation = {"desc": "cabinet", "articulation": ARTICULATION, "affordances": {"place": [{"bbox": [[0.1, 0.9], [0.05, 0.45]], "link": "drawer"}]}}
    dest = _build(blender, tmp_path, annotation, lambda source: _write_cabinet(source))
    (volume,) = yaml.safe_load((dest / ANNOTATION_NAME).read_text())["affordances"]["place"]
    assert volume["link"] == "drawer"
    assert volume["bbox"][0] == pytest.approx([0.1, 0.9], abs=0.02)
    assert volume["bbox"][1] == pytest.approx([0.05, 0.45], abs=0.02)
    assert volume["bbox"][2][0] == pytest.approx(0.3, abs=0.01)


def articulation(joints: list[dict]):
    names = {"body"} | {joint["child"] for joint in joints}
    return structure_articulation({"links": {name: [name] for name in sorted(names)}, "joints": joints})


def joint(child: str, kind: str, role: str | None = None, parent: str = "body") -> dict:
    value = {"name": f"j_{child}", "type": kind, "parent": parent, "child": child, "origin": [0.0, 0.0, 0.0], "axis": [0, 0, 1]}
    if kind in ("revolute", "prismatic"):
        value["limit"] = [0.0, 1.0]
    return value | ({} if role is None else {"role": role})


def test_moving_links_follow_roles_and_joint_types_with_their_subtrees():
    tree = articulation(
        [
            joint("door", "revolute", "door"),
            joint("lid", "revolute", "lid"),
            joint("window", "prismatic", "window"),
            joint("bare_hinge", "revolute"),
            joint("bare_slide", "prismatic"),
            joint("knob", "revolute", "knob"),
            joint("handle", "revolute", "handle"),
            joint("wheel", "continuous"),
            joint("plate", "fixed"),
            joint("door_knob", "revolute", "knob", parent="door"),
        ]
    )
    assert moving_links(tree) == {"door", "lid", "window", "bare_hinge", "bare_slide", "door_knob"}


def test_a_moving_role_wins_over_the_joint_type_and_a_fixture_role_over_a_revolute_type():
    assert moving_links(articulation([joint("a", "prismatic", "door"), joint("b", "continuous", "door"), joint("c", "revolute", "latch")])) == {"a", "b"}


def test_drawer_links_are_prismatic_joints_with_the_drawer_role_or_none():
    tree = articulation([joint("tray", "prismatic", "drawer"), joint("slider", "prismatic"), joint("flap", "prismatic", "flap"), joint("door", "revolute", "door"), joint("pull", "revolute", "handle", parent="tray")])
    assert drawer_links(tree) == {"tray": {"tray", "pull"}, "slider": {"slider"}}


def write_link(bundle, link: str, model) -> None:
    path = bundle / urdf_mesh(link)
    path.parent.mkdir(parents=True, exist_ok=True)
    points, triangles = model
    path.write_text("\n".join([f"v {x} {z} {-y}" for x, y, z in points] + [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in triangles]) + "\n")


def test_static_mesh_is_the_union_of_the_links_no_joint_moves_in_the_model_frame(tmp_path):
    tree = articulation([joint("door", "revolute", "door"), joint("knob", "revolute", "knob"), joint("tray", "prismatic", "drawer")])
    base, knob, door, tray = (mesh((x, x + 0.1, 0.0, 0.1, 0.0, 0.1)) for x in (0.0, 1.0, 2.0, 3.0))
    for link, model in (("body", base), ("knob", knob), ("door", door), ("tray", tray)):
        write_link(tmp_path, link, model)
    points, triangles = static_mesh(tmp_path, tree)
    assert len(points) == 16
    assert len(triangles) == 24
    assert triangles.max() == 15
    assert sorted({round(float(x), 3) for x in points[:, 0]}) == pytest.approx([0.0, 0.1, 1.0, 1.1])
    ((drawer, (tray_points, _)),) = drawer_meshes(tmp_path, tree).items()
    assert drawer == "tray"
    assert tray_points[:, 0].min() == pytest.approx(3.0)


def test_static_mesh_is_none_without_exported_link_meshes(tmp_path):
    assert static_mesh(tmp_path, articulation([joint("door", "revolute", "door")])) is None
    assert drawer_meshes(tmp_path, articulation([joint("tray", "prismatic", "drawer")])) == {}


def test_drawer_meshes_keep_the_deepest_link_of_a_slide_chain_and_travel_sums_the_chain(tmp_path):
    tree = articulation([joint("rail", "prismatic"), joint("tray", "prismatic", parent="rail"), joint("single", "prismatic", "drawer")])
    for link in ("body", "rail", "tray", "single"):
        write_link(tmp_path, link, mesh((0.0, 0.1, 0.0, 0.1, 0.0, 0.1)))
    assert sorted(drawer_meshes(tmp_path, tree)) == ["single", "tray"]
    assert drawer_travel(tree)["tray"] == pytest.approx([0.0, 0.0, 2.0])
    assert drawer_travel(tree)["rail"] == pytest.approx([0.0, 0.0, 1.0])
