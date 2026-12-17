import importlib.util
from collections import Counter
import re
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image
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


class FakeGemini:
    def __init__(self, names=(), keeps=((),)):
        self.names = list(names)
        self.keeps = list(keeps)
        self.calls = 0
        self.images = []
        self.usage = Counter()

    def image(self, path):
        self.images.append(Path(path))
        return Path(path)

    def ask(self, contents, schema):
        if schema is places.NAMES_SCHEMA:
            return {"objects": [{"path": path, "place": True} for path in self.names]}
        keep = self.keeps[self.calls % len(self.keeps)]
        self.calls += 1
        if keep is None:
            raise ConnectionError("quota")
        return {"keep": list(keep)}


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


def test_parse_keep_drops_numbers_outside_the_candidates():
    assert places.parse_keep({"keep": [1, 3, 4, 0, -1, True, "2", 2.0]}, 3) == {1, 3}
    assert places.parse_keep({}, 3) == set()


def test_consensus_keep_needs_a_strict_majority():
    assert places.consensus_keep([{1, 2}, {1, 3}, {1, 2}]) == [1, 2]
    assert places.consensus_keep([{1}, {2}]) == []
    assert places.consensus_keep([]) == []


def test_built_mesh_stands_the_obj_up_and_reads_the_bounding_box(tmp_path):
    write_built(tmp_path, "Office/Object/Shelf", SHELF, SHELF_BBOX)
    points, triangles, bbox = places.built_mesh(tmp_path, "Office/Object/Shelf")
    np.testing.assert_allclose(points, SHELF[0], atol=1e-9)
    assert triangles.tolist() == SHELF[1].tolist()
    assert bbox == SHELF_BBOX
    assert places.built_mesh(tmp_path, "Office/Object/Ghost") is None


@needs_geometry
def test_render_views_draw_every_candidate_on_both_views(tmp_path):
    from arena_simulation_setup.utils.affordance import Volume

    volumes = [Volume.parse(volume) for volume in SHELF_VOLUMES]
    topdown, front = places.render_views(*SHELF, volumes, SHELF_BBOX, tmp_path)
    for path, colors in ((topdown, places.PALETTE[2:3]), (front, places.PALETTE[:3])):
        pixels = np.asarray(Image.open(path).convert("RGB"))
        assert pixels.shape == (places.IMAGE_PX, places.IMAGE_PX, 3)
        assert (pixels != 255).any(axis=-1).mean() > 0.05
        for color in colors:
            assert (np.abs(pixels.astype(int) - color).sum(axis=-1) < 30).any()


@needs_geometry
def test_front_view_looks_at_the_open_side_and_fits_an_open_top(tmp_path):
    from arena_simulation_setup.utils.affordance import Volume

    board = Volume.parse({"bbox": [[-0.2, 0.2], [0.1, 0.5], [0.45, 0.8]], "access": ["+x"]})
    top = Volume.parse({"bbox": [[-0.2, 0.2], [-0.5, 0.5], [0.85, None]], "access": ["-x", "+x", "-y", "+y"]})
    assert places.front_side([top, board]) == "+x"
    assert places.front_side([top]) == "-y"
    points, triangles = mesh((-0.2, 0.2, -0.5, 0.5, 0.40, 0.45), (-0.2, 0.2, -0.5, 0.5, 0.80, 0.85))
    _, front = places.render_views(points, triangles, [board, top], BoundingBox(((-0.2, 0.2), (-0.5, 0.5), (0.0, 0.85))), tmp_path)
    pixels = np.asarray(Image.open(front).convert("RGB")).astype(int)
    _, columns = np.nonzero(np.abs(pixels - places.PALETTE[0]).sum(axis=-1) < 30)
    assert columns.min() > places.IMAGE_PX / 2
    rows, _ = np.nonzero(np.abs(pixels - places.PALETTE[1]).sum(axis=-1) < 30)
    assert rows.min() >= places.MARGIN_PX - 2


@needs_geometry
def test_review_keeps_the_numbers_a_majority_of_samples_name(tmp_path):
    gemini = FakeGemini(keeps=[[1, 3], [1, 3], [2]])
    proposals, kept = places.review_asset(gemini, "Office/Object/Shelf", *SHELF, SHELF_BBOX, tmp_path, 3)
    assert [volume.bbox[2][0] for volume in proposals] == pytest.approx([0.05, 0.45, 0.85])
    assert [volume.bbox[2][0] for volume in kept] == pytest.approx([0.05, 0.85])
    assert gemini.calls == 3
    assert {path.name for path in gemini.images} == {"topdown.png", "front.png"}


@needs_geometry
def test_review_survives_a_failed_sample_and_fails_when_all_fail(tmp_path):
    _, kept = places.review_asset(FakeGemini(keeps=[None, [1], [1]]), "Office/Object/Shelf", *SHELF, SHELF_BBOX, tmp_path, 3)
    assert len(kept) == 1
    with pytest.raises(RuntimeError, match="all 2 answers failed"):
        places.review_asset(FakeGemini(keeps=[None]), "Office/Object/Shelf", *SHELF, SHELF_BBOX, tmp_path, 2)


@needs_geometry
def test_review_without_proposals_asks_nothing(tmp_path):
    gemini = FakeGemini()
    flat = mesh((-0.5, 0.5, -0.5, 0.5, 0.0, 0.01))
    assert places.review_asset(gemini, "Office/Object/Mat", *flat, BoundingBox(((-0.5, 0.5), (-0.5, 0.5), (0.0, 0.01))), tmp_path, 3) == ([], [])
    assert gemini.calls == 0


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
    assert "--samples" in propose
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
    fake = FakeGemini(names=["Office/Object/Shelf", "Office/Object/Chair"], keeps=[[1, 3]])
    monkeypatch.setattr(seats, "Gemini", lambda model, thinking: fake)
    result = runner.invoke(app, ["semantic", "places", "propose", str(source), "--renders", str(renders), "--out", str(out), "--samples", "1"])
    assert result.exit_code == 0, result.output
    assert "1 of 1 untagged candidates can hold items" in plain(result.output)
    proposals = yaml.safe_load(out.read_text())
    assert list(proposals) == ["Office/Object/Shelf"]
    assert proposals["Office/Object/Shelf"]["tag"] is True
    assert [volume["bbox"][2][0] for volume in proposals["Office/Object/Shelf"]["place"]] == pytest.approx([0.05, 0.85])
    applied = runner.invoke(app, ["semantic", "places", "apply", str(out), str(source)])
    assert applied.exit_code == 0
    assert "wrote place volumes into 1 annotations, skipped 0" in applied.output
    data = yaml.safe_load(path.read_text())
    assert "hoi::place" in data["tags"]
    assert len(data["affordances"]["place"]) == 2


@needs_geometry
def test_cli_propose_only_tags_an_untagged_asset_it_keeps_surfaces_of(tmp_path, monkeypatch):
    source, renders, out = tmp_path / "source", tmp_path / "renders", tmp_path / "places.yaml"
    write_annotation(source, "Office/Object/Shelf", {"desc": "Shelf", "tags": ["kind::shelf"]})
    write_annotation(source, "Office/Object/Tagged", {"desc": "Shelf", "tags": ["kind::shelf", "hoi::place"]})
    command = ["semantic", "places", "propose", str(source), "--renders", str(renders), "--out", str(out), "--samples", "1"]
    for asset in ("Office/Object/Shelf", "Office/Object/Tagged"):
        write_built(renders, asset, SHELF, SHELF_BBOX)
        command += ["--only", asset]
    monkeypatch.setattr(seats, "Gemini", lambda model, thinking: FakeGemini(keeps=[[1]]))
    assert runner.invoke(app, command).exit_code == 0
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
def test_cli_propose_fails_with_the_saved_count_when_the_model_keeps_failing(tmp_path, monkeypatch):
    source, renders = tmp_path / "source", tmp_path / "renders"
    write_annotation(source, "Office/Object/Shelf", {"desc": "Shelf", "tags": ["hoi::place"]})
    write_built(renders, "Office/Object/Shelf", SHELF, SHELF_BBOX)
    monkeypatch.setattr(seats, "Gemini", lambda model, thinking: FakeGemini(keeps=[None]))
    result = runner.invoke(app, ["semantic", "places", "propose", str(source), "--renders", str(renders), "--out", str(tmp_path / "out.yaml"), "--samples", "2"])
    assert result.exit_code == 1
    assert "all 2 answers failed" in result.output
