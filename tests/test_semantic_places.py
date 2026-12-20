import importlib.util
from collections import Counter
import re
from pathlib import Path

import numpy as np
import pytest
import yaml
from test_seat_height import mesh
from typer.testing import CliRunner

from arena_assets.__main__ import app
from arena_assets.semantic import places, seats
from arena_assets.utils.geom import BoundingBox

runner = CliRunner()

needs_geometry = pytest.mark.skipif(importlib.util.find_spec("arena_simulation_setup") is None, reason="arena_simulation_setup comes with the Arena workspace")

SHELF = mesh((-0.5, 0.5, -0.2, 0.2, 0.0, 0.05), (-0.5, 0.5, -0.2, 0.2, 0.40, 0.45), (-0.5, 0.5, -0.2, 0.2, 0.80, 0.85))
SHELF_BBOX = BoundingBox(((-0.5, 0.5), (-0.2, 0.2), (0.0, 0.85)))
SHELF_VOLUMES = [{"bbox": [[-0.5, 0.5], [-0.2, 0.2], [0.05, 0.4]]}, {"bbox": [[-0.5, 0.5], [-0.2, 0.2], [0.45, 0.8]]}, {"bbox": [[-0.5, 0.5], [-0.2, 0.2], [0.85, None]]}]


def plain(text: str) -> str:
    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", text).split())


def write_annotation(root: Path, asset: str, data: dict) -> Path:
    path = root / asset / "annotation.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data))
    return path


def write_built(root: Path, asset: str, model: tuple[np.ndarray, np.ndarray], bbox: BoundingBox) -> None:
    name = Path(asset).name
    write_annotation(root, asset, {"name": name, "bounding_box": [list(side) for side in bbox]})
    obj = root / asset / f"{name}.obj" / f"{name}.obj"
    obj.parent.mkdir(parents=True, exist_ok=True)
    points, triangles = model
    lines = [f"v {x} {z} {-y}" for x, y, z in points] + [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in triangles]
    obj.write_text("\n".join(lines) + "\n")


CABINET_BODY = mesh((-0.5, 0.5, -0.2, 0.2, 0.0, 0.05), (-0.5, 0.5, -0.2, 0.2, 0.75, 0.8), (-0.5, -0.45, -0.2, 0.2, 0.05, 0.75), (0.45, 0.5, -0.2, 0.2, 0.05, 0.75), (-0.45, 0.45, 0.15, 0.2, 0.05, 0.75))
CABINET_DOOR = mesh((-0.45, 0.45, -0.2, -0.17, 0.05, 0.75))
CABINET_BBOX = BoundingBox(((-0.5, 0.5), (-0.2, 0.2), (0.0, 0.8)))
CABINET_ARTICULATION = {
    "links": {"body": ["body"], "door": ["door"]},
    "joints": [{"name": "hinge", "type": "revolute", "parent": "body", "child": "door", "origin": [-0.45, -0.2, 0.4], "axis": [0, 0, 1], "limit": [0.0, 1.5], "role": "door"}],
}
DRAWER_BODY = mesh((-0.5, 0.5, 0.1, 0.2, 0.0, 0.8))
DRAWER_TRAY = mesh((-0.4, 0.4, -0.2, 0.1, 0.1, 0.15), (-0.4, -0.37, -0.2, 0.1, 0.15, 0.3), (0.37, 0.4, -0.2, 0.1, 0.15, 0.3), (-0.4, 0.4, 0.07, 0.1, 0.15, 0.3), (-0.4, 0.4, -0.2, -0.17, 0.15, 0.3))
DRAWER_ARTICULATION = {
    "links": {"body": ["body"], "drawer": ["drawer"]},
    "joints": [{"name": "slide", "type": "prismatic", "parent": "body", "child": "drawer", "origin": [0.0, -0.2, 0.1], "axis": [0, -1, 0], "limit": [0.0, 0.2], "role": "drawer"}],
}


def write_obj(path: Path, model: tuple[np.ndarray, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    points, triangles = model
    lines = [f"v {x} {z} {-y}" for x, y, z in points] + [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in triangles]
    path.write_text("\n".join(lines) + "\n")


def write_articulated(root: Path, asset: str, articulation: dict | None, links: dict[str, tuple[np.ndarray, np.ndarray]], bbox: BoundingBox) -> None:
    from arena_assets.impl.articulation import urdf_mesh

    data = {"name": Path(asset).name, "bounding_box": [list(side) for side in bbox]}
    if articulation is not None:
        data["articulation"] = articulation
    write_annotation(root, asset, data)
    for link, model in links.items():
        write_obj(root / asset / urdf_mesh(link), model)


class FakeGemini:
    def __init__(self, names=()):
        self.names = list(names)
        self.usage = Counter()

    def ask(self, contents, schema):
        return {"objects": [{"path": path, "place": True} for path in self.names]}


def test_classify_tags_candidates_by_kind_and_leaves_sitting_kinds_out(tmp_path):
    write_annotation(tmp_path, "Office/Object/Desk", {"tags": ["kind::desk"]})
    write_annotation(tmp_path, "Office/Object/Shelf", {"tags": ["kind::shelf", "hoi::place"]})
    write_annotation(tmp_path, "Office/Object/Chair", {"tags": ["kind::chair"]})
    write_annotation(tmp_path, "Office/Object/Daybed", {"tags": ["kind::bed", "kind::table"]})
    write_annotation(tmp_path, "Office/Object/Lamp", {"tags": ["kind::decor"]})
    write_annotation(tmp_path, "Office/Object/Plain", {"desc": "no tags"})
    tagged, candidates = places.classify(seats.object_annotations(tmp_path))
    assert tagged == ["Office/Object/Shelf"]
    assert candidates == ["Office/Object/Desk"]


def test_parse_placeable_keeps_known_asset_paths_answered_true():
    response = {"objects": [{"path": "Office/Object/Desk", "place": True}, {"path": "Office/Object/Lamp", "place": False}, {"path": "Desk", "place": True}]}
    assert places.parse_placeable(response, ["Office/Object/Desk", "Office/Object/Lamp"]) == {"Office/Object/Desk"}


def test_place_tag_is_a_value_of_the_hoi_facet():
    from arena_assets.semantic.taxonomy import load_spec

    assert "place" in load_spec().facets["hoi"].values_for("object")


def test_built_mesh_stands_the_obj_up_and_reads_the_bounding_box(tmp_path):
    write_built(tmp_path, "Office/Object/Shelf", SHELF, SHELF_BBOX)
    points, triangles, bbox = places.built_mesh(tmp_path, "Office/Object/Shelf")
    np.testing.assert_allclose(points, SHELF[0], atol=1e-9)
    assert triangles.tolist() == SHELF[1].tolist()
    assert bbox == SHELF_BBOX
    assert places.built_mesh(tmp_path, "Office/Object/Ghost") is None


@needs_geometry
def test_apply_writes_volumes_and_the_tag_and_leaves_sit_slots_alone(tmp_path):
    sit = [{"bbox": [[0.6, 0.9], [0.0, 0.3]], "yaw": "-y"}]
    path = write_annotation(tmp_path, "Office/Object/Shelf", {"desc": "Shelf", "tags": ["kind::shelf"], "affordances": {"sit": sit}})
    assert places.apply_places({"Office/Object/Shelf": {"tag": True, "place": SHELF_VOLUMES}}, tmp_path) == (["Office/Object/Shelf"], [])
    data = yaml.safe_load(path.read_text())
    assert data["tags"] == ["kind::shelf", "hoi::place"]
    assert data["affordances"]["sit"] == sit
    assert data["affordances"]["place"] == SHELF_VOLUMES


@needs_geometry
def test_apply_keeps_existing_volumes_unless_overwriting(tmp_path):
    existing = [{"bbox": [[0.0, 0.5], [0.0, 0.5]]}]
    path = write_annotation(tmp_path, "Office/Object/Desk", {"affordances": {"place": existing}})
    proposals = {"Office/Object/Desk": {"tag": True, "place": SHELF_VOLUMES[:1]}, "Office/Object/Ghost": {"tag": False, "place": []}}
    assert places.apply_places(proposals, tmp_path) == ([], ["Office/Object/Desk", "Office/Object/Ghost"])
    assert yaml.safe_load(path.read_text())["affordances"]["place"] == existing
    places.apply_places(proposals, tmp_path, overwrite=True)
    assert yaml.safe_load(path.read_text())["affordances"]["place"] == SHELF_VOLUMES[:1]


@needs_geometry
def test_apply_rejects_a_volume_over_a_sit_slot_and_a_two_side_bbox_before_writing(tmp_path):
    bench = write_annotation(tmp_path, "Office/Object/Bench", {"affordances": {"sit": [{"bbox": [[0.0, 0.5], [0.0, 0.5]], "yaw": "-y"}]}})
    shelf = write_annotation(tmp_path, "Office/Object/Shelf", {"desc": "Shelf"})
    over = {"Office/Object/Shelf": {"tag": True, "place": SHELF_VOLUMES}, "Office/Object/Bench": {"tag": True, "place": [{"bbox": [[0.2, 0.6], [0.2, 0.6], [0.4, None]]}]}}
    with pytest.raises(ValueError, match="Office/Object/Bench: place volume 0 overlaps sit slot 0"):
        places.apply_places(over, tmp_path)
    with pytest.raises(ValueError, match="Office/Object/Shelf: place volume 0 is invalid"):
        places.apply_places({"Office/Object/Shelf": {"tag": True, "place": [{"bbox": [[0.0, 0.5], [0.0, 0.5]]}]}}, tmp_path)
    assert yaml.safe_load(shelf.read_text()) == {"desc": "Shelf"}
    assert "place" not in yaml.safe_load(bench.read_text())["affordances"]


@needs_geometry
def test_apply_of_an_empty_proposal_removes_volumes_and_leaves_other_keys(tmp_path):
    path = write_annotation(tmp_path, "Office/Object/Shelf", {"desc": "Shelf", "affordances": {"place": SHELF_VOLUMES}})
    places.apply_places({"Office/Object/Shelf": {"tag": False, "place": []}}, tmp_path, overwrite=True)
    assert yaml.safe_load(path.read_text()) == {"desc": "Shelf"}


def test_cli_places_without_verb_lists_verbs():
    output = plain(runner.invoke(app, ["semantic", "places"]).output)
    assert "propose" in output
    assert "apply" in output


def test_cli_propose_and_apply_without_arguments_show_their_help():
    propose = plain(runner.invoke(app, ["semantic", "places", "propose"]).output)
    assert "--renders" in propose
    assert "--only" in propose
    assert "--samples" not in propose
    assert "--overwrite" in plain(runner.invoke(app, ["semantic", "places", "apply"]).output)


def test_cli_propose_rejects_unknown_assets_before_calling_gemini(tmp_path):
    write_annotation(tmp_path, "Office/Object/Desk", {"desc": "Desk"})
    result = runner.invoke(app, ["semantic", "places", "propose", str(tmp_path), "--renders", str(tmp_path), "--out", str(tmp_path / "out.yaml"), "--only", "Office/Object/Ghost"])
    assert result.exit_code == 1
    assert "no source annotation for Office/Object/Ghost" in result.output


def test_cli_propose_rejects_an_out_file_that_is_not_a_proposals_mapping(tmp_path):
    write_annotation(tmp_path, "Office/Object/Desk", {"desc": "Desk"})
    out = tmp_path / "out.yaml"
    out.write_text("- Office/Object/Desk\n")
    result = runner.invoke(app, ["semantic", "places", "propose", str(tmp_path), "--renders", str(tmp_path), "--out", str(out), "--only", "Office/Object/Desk"])
    assert result.exit_code == 1
    assert "does not map asset paths to place volumes" in result.output


@needs_geometry
def test_cli_propose_then_apply_tags_and_annotates_a_table_like_object(tmp_path, monkeypatch):
    source, renders, out = tmp_path / "source", tmp_path / "renders", tmp_path / "places.yaml"
    path = write_annotation(source, "Office/Object/Shelf", {"desc": "Shelf", "tags": ["kind::shelf"]})
    write_annotation(source, "Office/Object/Chair", {"desc": "Chair", "tags": ["kind::chair"]})
    write_built(renders, "Office/Object/Shelf", SHELF, SHELF_BBOX)
    fake = FakeGemini(names=["Office/Object/Shelf", "Office/Object/Chair"])
    monkeypatch.setattr(seats, "Gemini", lambda model, thinking: fake)
    result = runner.invoke(app, ["semantic", "places", "propose", str(source), "--renders", str(renders), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "1 of 1 untagged candidates can hold items" in plain(result.output)
    proposals = yaml.safe_load(out.read_text())
    assert list(proposals) == ["Office/Object/Shelf"]
    assert proposals["Office/Object/Shelf"]["tag"] is True
    assert [volume["bbox"][2][0] for volume in proposals["Office/Object/Shelf"]["place"]] == pytest.approx([0.05, 0.45, 0.85])
    assert proposals["Office/Object/Shelf"]["dropped"] == []
    applied = runner.invoke(app, ["semantic", "places", "apply", str(out), str(source)])
    assert applied.exit_code == 0
    assert "wrote place volumes into 1 annotations, skipped 0" in applied.output
    data = yaml.safe_load(path.read_text())
    assert "hoi::place" in data["tags"]
    assert len(data["affordances"]["place"]) == 3


@needs_geometry
def test_cli_propose_only_needs_no_gemini_key_and_tags_an_untagged_asset_it_keeps_volumes_of(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    source, renders, out = tmp_path / "source", tmp_path / "renders", tmp_path / "places.yaml"
    write_annotation(source, "Office/Object/Shelf", {"desc": "Shelf", "tags": ["kind::shelf"]})
    write_annotation(source, "Office/Object/Tagged", {"desc": "Shelf", "tags": ["kind::shelf", "hoi::place"]})
    command = ["semantic", "places", "propose", str(source), "--renders", str(renders), "--out", str(out)]
    for asset in ("Office/Object/Shelf", "Office/Object/Tagged"):
        write_built(renders, asset, SHELF, SHELF_BBOX)
        command += ["--only", asset]
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
    assert {asset: entry["tag"] for asset, entry in yaml.safe_load(out.read_text()).items()} == {"Office/Object/Shelf": True, "Office/Object/Tagged": False}


@needs_geometry
def test_cli_propose_names_the_assets_without_a_built_mesh(tmp_path, monkeypatch):
    source, renders = tmp_path / "source", tmp_path / "renders"
    write_annotation(source, "Office/Object/Desk", {"desc": "Desk", "tags": ["kind::desk", "hoi::place"]})
    renders.mkdir()
    monkeypatch.setattr(seats, "Gemini", lambda model, thinking: FakeGemini())
    result = runner.invoke(app, ["semantic", "places", "propose", str(source), "--renders", str(renders), "--out", str(tmp_path / "out.yaml")])
    assert result.exit_code == 0
    assert "1 assets have no built obj" in plain(result.output)
    assert "Office/Object/Desk" in plain(result.output)


@needs_geometry
def test_link_split_drops_the_door_link_so_the_compartment_behind_it_is_found(tmp_path):
    whole = (np.concatenate([CABINET_BODY[0], CABINET_DOOR[0]]), np.concatenate([CABINET_BODY[1], CABINET_DOOR[1] + len(CABINET_BODY[0])]))
    write_articulated(tmp_path, "Home/Object/Cabinet", CABINET_ARTICULATION, {"body": CABINET_BODY, "door": CABINET_DOOR}, CABINET_BBOX)
    articulated, split = places.link_split(tmp_path, "Home/Object/Cabinet")
    assert articulated
    assert split[1] == {}
    shut = places.mesh_proposals(*whole, CABINET_BBOX)
    assert [volume.bbox[2][0] for volume in shut] == pytest.approx([0.8])
    opened = places.mesh_proposals(*whole, CABINET_BBOX, split)
    closed = [volume for volume in opened if not volume.open_top]
    assert len(closed) == 1
    assert closed[0].bbox[2] == pytest.approx((0.05, 0.75))
    assert closed[0].link is None
    assert closed[0].bbox[1][0] >= -0.17 - 1e-6
    assert places.full_mesh_violations(closed[0], places.whole_mesh(split)) == 0


@needs_geometry
def test_a_drawer_link_gets_its_own_pass_and_its_volumes_carry_the_link(tmp_path):
    write_articulated(tmp_path, "Home/Object/Chest", DRAWER_ARTICULATION, {"body": DRAWER_BODY, "drawer": DRAWER_TRAY}, BoundingBox(((-0.5, 0.5), (-0.2, 0.2), (0.0, 0.8))))
    _, split = places.link_split(tmp_path, "Home/Object/Chest")
    assert list(split[1]) == ["drawer"]
    found = places.mesh_proposals(*DRAWER_BODY, BoundingBox(((-0.5, 0.5), (-0.2, 0.2), (0.0, 0.8))), split)
    on_drawer = [volume for volume in found if volume.link == "drawer"]
    assert len(on_drawer) == 1
    assert on_drawer[0].bbox[2][0] == pytest.approx(0.15)
    assert not on_drawer[0].open_top
    assert on_drawer[0].bbox[2][1] == pytest.approx(0.3)


@needs_geometry
def test_link_split_tells_an_articulated_asset_without_link_meshes_from_a_plain_one(tmp_path):
    write_articulated(tmp_path, "Home/Object/Cabinet", CABINET_ARTICULATION, {}, CABINET_BBOX)
    write_articulated(tmp_path, "Home/Object/Plain", None, {}, CABINET_BBOX)
    assert places.link_split(tmp_path, "Home/Object/Cabinet") == (True, None)
    assert places.link_split(tmp_path, "Home/Object/Plain") == (False, None)


@needs_geometry
def test_cli_propose_says_it_fell_back_to_the_whole_mesh_for_an_articulated_asset_without_link_meshes(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    source, renders = tmp_path / "source", tmp_path / "renders"
    write_annotation(source, "Home/Object/Cabinet", {"desc": "Cabinet", "tags": ["hoi::place"]})
    write_articulated(renders, "Home/Object/Cabinet", CABINET_ARTICULATION, {}, CABINET_BBOX)
    write_obj(renders / "Home/Object/Cabinet" / "Cabinet.obj" / "Cabinet.obj", (np.concatenate([CABINET_BODY[0], CABINET_DOOR[0]]), np.concatenate([CABINET_BODY[1], CABINET_DOOR[1] + len(CABINET_BODY[0])])))
    result = runner.invoke(app, ["semantic", "places", "propose", str(source), "--renders", str(renders), "--out", str(tmp_path / "out.yaml"), "--only", "Home/Object/Cabinet"])
    assert result.exit_code == 0, result.output
    assert "no link meshes" in plain(result.output)
    assert "whole mesh" in plain(result.output)


def cat(*models):
    offsets = np.cumsum([0, *(len(points) for points, _ in models[:-1])])
    return np.concatenate([points for points, _ in models]), np.concatenate([triangles + offset for (_, triangles), offset in zip(models, offsets, strict=True)])


def tray(floor_top: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    return mesh((-0.4, 0.4, -0.2, 0.1, 0.1, floor_top), (-0.4, -0.37, -0.2, 0.1, floor_top, 0.3), (0.37, 0.4, -0.2, 0.1, floor_top, 0.3), (-0.4, 0.4, 0.07, 0.1, floor_top, 0.3), (-0.4, 0.4, -0.2, -0.17, floor_top, 0.3))


def bay_body(*extra):
    return mesh((-0.5, 0.5, -0.2, 0.2, 0.0, 0.05), (-0.5, 0.5, -0.2, 0.2, 0.75, 0.8), (-0.5, -0.45, -0.2, 0.2, 0.05, 0.75), (0.45, 0.5, -0.2, 0.2, 0.05, 0.75), (-0.45, 0.45, 0.15, 0.2, 0.05, 0.75), *extra)


def drawer_split(tmp_path, body, links, articulation):
    bbox = BoundingBox(((-0.5, 0.5), (-0.5, 0.2), (0.0, 0.8)))
    write_articulated(tmp_path, "Home/Object/Chest", articulation, {"body": body, **links}, bbox)
    return bbox, places.link_split(tmp_path, "Home/Object/Chest")[1]


def slide(child: str, parent: str = "body", role: str | None = "drawer", limit: float = 0.2) -> dict:
    return {"name": f"slide_{child}", "type": "prismatic", "parent": parent, "child": child, "origin": [0.0, 0.0, 0.0], "axis": [0, -1, 0], "limit": [0.0, limit]} | ({} if role is None else {"role": role})


@needs_geometry
def test_a_drawer_with_a_bottom_panel_thinner_than_3_cm_still_gets_a_volume(tmp_path):
    bbox, split = drawer_split(tmp_path, bay_body(), {"drawer": tray(0.12)}, {"links": {"body": ["body"], "drawer": ["drawer"]}, "joints": [slide("drawer")]})
    (volume,) = [volume for volume in places.mesh_proposals(*cat(bay_body(), tray(0.12)), bbox, split) if volume.link == "drawer"]
    assert volume.bbox[2][0] == pytest.approx(0.12)


@needs_geometry
def test_a_bay_volume_a_closed_drawer_sits_in_is_shrunk_to_clear_the_drawer(tmp_path):
    bbox, split = drawer_split(tmp_path, bay_body(), {"drawer": tray()}, {"links": {"body": ["body"], "drawer": ["drawer"]}, "joints": [slide("drawer")]})
    from arena_assets.utils.affordance import place_volumes

    raw = [volume for volume in place_volumes(*split[0], ((-0.5, 0.5), (-0.5, 0.2)), 0.0) if not volume.open_top]
    assert raw
    assert all(places.full_mesh_violations(volume, places.whole_mesh(split)) for volume in raw)
    found = places.mesh_proposals(*cat(bay_body(), tray()), bbox, split)
    assert all(places.full_mesh_violations(volume, places.whole_mesh(split)) == 0 for volume in found)
    assert all(volume.bbox[2][1] <= 0.1 or volume.bbox[2][0] >= 0.3 for volume in found if volume.link is None and not volume.open_top)
    assert [volume.link for volume in found if volume.link == "drawer"] == ["drawer"]


@needs_geometry
def test_a_slide_link_holding_a_drawer_link_yields_the_drawer_once(tmp_path):
    rail = mesh((0.41, 0.43, -0.2, 0.1, 0.1, 0.12))
    articulation = {"links": {"body": ["body"], "rail": ["rail"], "drawer": ["drawer"]}, "joints": [slide("rail", role=None), slide("drawer", parent="rail", role=None, limit=0.1)]}
    bbox, split = drawer_split(tmp_path, bay_body(), {"rail": rail, "drawer": tray()}, articulation)
    assert list(split[1]) == ["drawer"]
    assert split[2]["drawer"] == pytest.approx([0.0, -0.3, 0.0])
    found = places.mesh_proposals(*cat(bay_body(), rail, tray()), bbox, split)
    assert [volume.link for volume in found if volume.link is not None] == ["drawer"]


@needs_geometry
def test_a_drawer_volume_ceiling_clears_a_divider_above_it_and_a_post_in_its_open_pose(tmp_path):
    articulation = {"links": {"body": ["body"], "drawer": ["drawer"]}, "joints": [slide("drawer")]}
    divider = (-0.4, 0.4, -0.15, 0.05, 0.2, 0.22)
    bbox, split = drawer_split(tmp_path, bay_body(divider), {"drawer": tray()}, articulation)
    (volume,) = [volume for volume in places.mesh_proposals(*cat(bay_body(divider), tray()), bbox, split) if volume.link == "drawer"]
    assert 0.15 < volume.bbox[2][1] <= 0.2
    post = (-0.1, 0.1, -0.35, -0.25, 0.22, 0.26)
    bbox, split = drawer_split(tmp_path, bay_body(post), {"drawer": tray()}, articulation)
    (volume,) = [volume for volume in places.mesh_proposals(*cat(bay_body(post), tray()), bbox, split) if volume.link == "drawer"]
    assert 0.15 < volume.bbox[2][1] <= 0.22
    from arena_assets.utils.affordance import Triangles, prism_violations

    assert prism_violations(Triangles.of(*split[0]), volume) == 0
    assert prism_violations(Triangles.of(split[0][0] - split[2]["drawer"], split[0][1]), volume) == 0
    assert places.full_mesh_violations(volume, places.whole_mesh(split)) == 0


@needs_geometry
def test_a_drawer_volume_that_cannot_clear_the_body_is_dropped(tmp_path):
    articulation = {"links": {"body": ["body"], "drawer": ["drawer"]}, "joints": [slide("drawer")]}
    low = (-0.4, 0.4, -0.15, 0.05, 0.16, 0.2)
    bbox, split = drawer_split(tmp_path, bay_body(low), {"drawer": tray()}, articulation)
    assert [volume for volume in places.mesh_proposals(*cat(bay_body(low), tray()), bbox, split) if volume.link == "drawer"] == []


def closed(x, y, z, **fields):
    from arena_simulation_setup.utils.affordance import Volume

    return Volume.parse({"bbox": [list(x), list(y), list(z)], **fields})


@needs_geometry
def test_drop_reason_drops_every_volume_of_a_cookware_or_sanitary_kind_and_keeps_a_grill_lid():
    open_top = closed((0.0, 0.5), (0.0, 0.5), (0.5, None))
    shelf = closed((0.0, 0.5), (0.0, 0.5), (0.1, 0.4))
    for kind in places.HOT_KINDS:
        assert [places.drop_reason(volume, {kind}, 0.0) for volume in (open_top, shelf)] == ["hot or wet surface"] * 2
    assert [places.drop_reason(volume, {"grill"}, 0.0) for volume in (open_top, shelf)] == [None, None]


@needs_geometry
def test_drop_reason_drops_the_open_top_of_equipment_but_keeps_its_shelves_and_link_volumes():
    top = closed((0.0, 0.5), (0.0, 0.5), (0.5, None))
    shelf = closed((0.0, 0.5), (0.0, 0.5), (0.1, 0.4))
    tray = closed((0.0, 0.5), (0.0, 0.5), (0.1, None), link="drawer")
    for kind in places.HOUSING_KINDS:
        assert places.drop_reason(top, {kind}, 0.0) == "housing top of equipment"
        assert places.drop_reason(shelf, {kind}, 0.0) is None
        assert places.drop_reason(tray, {kind}, 0.0) is None
    assert places.drop_reason(top, {"table"}, 0.0) is None


@needs_geometry
def test_drop_reason_drops_a_compartment_or_an_open_top_narrower_than_15_cm_by_its_smallest_footprint_width():
    assert places.drop_reason(closed((0.0, 0.14), (0.0, 0.6), (0.1, 0.4)), set(), 0.0) == "compartment under 15 cm a side"
    assert places.drop_reason(closed((0.0, 0.6), (0.0, 0.14), (0.1, 0.4)), set(), 0.0) == "compartment under 15 cm a side"
    assert places.drop_reason(closed((0.0, 0.16), (0.0, 0.6), (0.1, 0.4)), set(), 0.0) is None
    assert places.drop_reason(closed((0.0, 0.14), (0.0, 0.6), (0.5, None)), set(), 0.0) == "top with room for a 15 cm item on under half its area"
    assert places.drop_reason(closed((0.0, 0.16), (0.0, 0.6), (0.5, None)), set(), 0.0) is None


@needs_geometry
def test_drop_reason_measures_a_polygon_footprint_over_its_edge_directions():
    import shapely
    from arena_simulation_setup.utils.affordance import Volume

    sliver = Volume.region(shapely.Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 0.1), (0.0, 0.1)]), (0.1, 0.4))
    wedge = Volume.region(shapely.Polygon([(0.0, 0.0), (0.6, 0.0), (0.0, 0.6)]), (0.1, 0.4))
    ring = Volume.region(shapely.Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], [[(0.1, 0.1), (0.1, 0.9), (0.9, 0.9), (0.9, 0.1)]]), (0.1, 0.4))
    assert places.drop_reason(ring, set(), 0.0) == "compartment under 15 cm a side"
    assert places.drop_reason(sliver, set(), 0.0) == "compartment under 15 cm a side"
    assert places.drop_reason(wedge, set(), 0.0) is None


@needs_geometry
def test_drop_reason_drops_a_closed_volume_with_less_than_8_cm_of_headroom():
    assert places.drop_reason(closed((0.0, 0.5), (0.0, 0.5), (0.1, 0.24)), set(), 0.0) == "headroom under 15 cm"
    assert places.drop_reason(closed((0.0, 0.5), (0.0, 0.5), (0.1, 0.26)), set(), 0.0) is None


@needs_geometry
def test_drop_reason_drops_a_low_pocket_at_the_object_floor_open_on_two_opposite_sides_only():
    low = {"bbox": [[0.0, 0.5], [0.0, 0.5], [0.02, 0.17]]}
    assert places.drop_reason(closed([0.0, 0.5], [0.0, 0.5], [0.02, 0.4], access=["-y", "+y"]), set(), 0.0) is None
    assert places.drop_reason(closed(*low["bbox"], access=["-x", "+x"]), set(), 0.0) == "pocket at the object floor open through"
    assert places.drop_reason(closed(*low["bbox"], access=["-y", "+y"]), set(), 0.0) == "pocket at the object floor open through"
    assert places.drop_reason(closed(*low["bbox"], access=["-x", "+y"]), set(), 0.0) is None
    assert places.drop_reason(closed(*low["bbox"], access=["+x"]), set(), 0.0) is None
    assert places.drop_reason(closed(*low["bbox"], access=["-x", "+x"]), set(), -0.1) is None


@needs_geometry
def test_drop_reason_keeps_tall_open_roofs_and_drawer_volumes():
    assert places.drop_reason(closed((0.0, 0.5), (0.0, 0.5), (1.9, None), access=["-x", "+x", "-y", "+y"]), {"cabinet"}, 0.0) is None
    assert places.drop_reason(closed((0.0, 0.5), (0.0, 0.5), (0.05, 0.3), link="drawer", access=["-y"]), {"cabinet"}, 0.0) is None


@needs_geometry
def test_sort_volumes_returns_dropped_entries_with_their_reason():
    keep = closed((0.0, 0.5), (0.0, 0.5), (0.1, 0.4))
    drop = closed((0.0, 0.1), (0.0, 0.5), (0.1, 0.4))
    kept, dropped = places.sort_volumes([keep, drop], set(), 0.0)
    assert kept == [keep]
    assert dropped == [{**drop.unstructure(), "reason": "compartment under 15 cm a side"}]


@needs_geometry
def test_kinds_of_reads_the_kind_tags_of_a_source_annotation(tmp_path):
    path = write_annotation(tmp_path, "Lab/Object/Bench", {"tags": ["kind::table", "kind::equipment", "hoi::place"]})
    assert places.kinds_of(path) == {"table", "equipment"}


def test_describe_names_the_shape_of_box_circle_and_polygon_entries():
    assert places.describe({"bbox": [[0, 1], [0, 1], [0.5, None]], "reason": "x"}) == "bbox [[0, 1], [0, 1], [0.5, None]]"
    assert places.describe({"circle": {"center": [0, 0], "r": 0.3}, "z": [0.8, None]}) == "circle {'center': [0, 0], 'r': 0.3}, z [0.8, None]"
    assert places.describe({"polygon": [[0, 0], [1, 0], [0, 1]], "z": [0.1, 0.4], "link": "drawer"}) == "polygon [[0, 0], [1, 0], [0, 1]], z [0.1, 0.4], link drawer"


@needs_geometry
def test_a_polygon_entry_with_a_hole_round_trips_through_propose_and_apply(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    import shapely
    from arena_simulation_setup.utils.affordance import Volume

    source, out = tmp_path / "source", tmp_path / "places.yaml"
    path = write_annotation(source, "Office/Object/Desk", {"desc": "Desk", "tags": ["kind::desk"]})
    ring = Volume.region(shapely.Polygon([(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)], [[(-0.2, -0.2), (-0.2, 0.2), (0.2, 0.2), (0.2, -0.2)]]), (0.7, None))
    entry = ring.unstructure()
    assert "holes" in entry
    out.write_text(yaml.safe_dump({"Office/Object/Desk": {"tag": True, "place": [entry], "dropped": []}}))
    result = runner.invoke(app, ["semantic", "places", "apply", str(out), str(source)])
    assert result.exit_code == 0, result.output
    written = yaml.safe_load(path.read_text())["affordances"]["place"]
    assert written == [entry]
    assert Volume.parse(written[0]).footprint.equals(ring.footprint)
    assert Volume.parse(written[0]).footprint.area == pytest.approx(0.84)


@needs_geometry
def test_drop_reason_drops_every_volume_of_a_bag():
    assert places.drop_reason(closed((0.0, 0.5), (0.0, 0.5), (0.3, None)), {"bag"}, 0.0) == "soft goods"
    assert places.drop_reason(closed((0.0, 0.5), (0.0, 0.5), (0.1, 0.3)), {"bag"}, 0.0) == "soft goods"


@needs_geometry
def test_drop_reason_drops_an_open_top_of_thin_strips_and_keeps_a_board_with_a_narrow_arm():
    from arena_simulation_setup.utils.affordance import Volume
    from shapely.geometry import Polygon

    strips = Polygon([(0.0, 0.0), (0.06, 0.0), (0.06, 0.8), (0.6, 0.8), (0.6, 0.86), (0.0, 0.86)])
    assert places.drop_reason(Volume.region(strips, (0.3, float("inf"))), {"shelf"}, 0.0) == "top with room for a 15 cm item on under half its area"
    board = Polygon([(0.0, 0.0), (0.6, 0.0), (0.6, 0.4), (0.06, 0.4), (0.06, 0.7), (0.0, 0.7)])
    assert places.drop_reason(Volume.region(board, (0.3, float("inf"))), {"table"}, 0.0) is None


@needs_geometry
def test_drop_reason_drops_every_volume_of_furniture_to_lie_on():
    top = closed((0.0, 0.5), (0.0, 0.5), (0.4, None))
    shelf = closed((0.0, 0.5), (0.0, 0.5), (0.1, 0.35))
    assert [places.drop_reason(volume, {"table"}, 0.0, {"lie"}) for volume in (top, shelf)] == ["furniture to lie on"] * 2
    assert places.drop_reason(top, {"table"}, 0.0, {"touch"}) is None


@needs_geometry
def test_drop_reason_drops_an_open_top_under_five_hundredths_of_a_square_meter_and_keeps_a_small_shelf():
    assert places.drop_reason(closed((0.0, 0.2), (0.0, 0.2), (0.4, None)), set(), 0.0) == "top under 0.05 m2"
    assert places.drop_reason(closed((0.0, 0.25), (0.0, 0.25), (0.4, None)), set(), 0.0) is None
    assert places.drop_reason(closed((0.0, 0.2), (0.0, 0.2), (0.1, 0.4)), set(), 0.0) is None


def test_uses_of_reads_the_hoi_tags_of_a_source_annotation(tmp_path):
    path = tmp_path / "annotation.yaml"
    path.write_text(yaml.safe_dump({"tags": ["kind::table", "hoi::lie", "hoi::touch"]}))
    assert places.uses_of(path) == {"lie", "touch"}
