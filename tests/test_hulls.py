import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial import ConvexHull

from arena_assets import hulls
from arena_assets.hulls import Shape
from arena_assets.hulls.cut import MAX_PIECES, cut, error_limit


@pytest.fixture(autouse=True)
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ARENA_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data"


def box(low: tuple, high: tuple) -> trimesh.Trimesh:
    return trimesh.creation.box(bounds=[low, high])


def table() -> list[trimesh.Trimesh]:
    legs = [box((x, y, 0.0), (x + 0.05, y + 0.05, 0.7)) for x in (0.0, 1.15) for y in (0.0, 0.75)]
    return [box((0.0, 0.0, 0.7), (1.2, 0.8, 0.74)), *legs]


def export(path: Path, *meshes: trimesh.Trimesh) -> Path:
    trimesh.Scene(list(meshes)).export(str(path))
    return path


def inside(point: tuple, pieces) -> bool:
    planes = [ConvexHull(piece).equations for piece in pieces]
    return any((plane[:, :3] @ np.asarray(point) + plane[:, 3]).max() <= 0.0 for plane in planes)


def mug() -> trimesh.Trimesh:
    cup = trimesh.creation.annulus(r_min=0.035, r_max=0.04, height=0.1, sections=48)
    floor = trimesh.creation.cylinder(radius=0.04, height=0.005, sections=48)
    floor.apply_translation((0.0, 0.0, -0.0475))
    ring = trimesh.creation.torus(major_radius=0.025, minor_radius=0.005, major_sections=32, minor_sections=12)
    ring.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1.0, 0.0, 0.0)))
    ring.apply_translation((0.06, 0.0, 0.0))
    return trimesh.util.concatenate([cup, floor, ring])


def test_separate_convex_parts_stay_as_they_are():
    meshes = table()
    found = cut(meshes)
    assert found.concave == 0
    corners = sorted(np.array([[piece.min(axis=0), piece.max(axis=0)] for piece in found.pieces]).round(4).tolist())
    assert corners == sorted(np.array([mesh.bounds for mesh in meshes]).round(4).tolist())


def test_pieces_beyond_the_limit_are_joined():
    pieces = cut([box((0.1 * (i % 19), 0.1 * (i // 19), 0.0), (0.1 * (i % 19) + 0.05, 0.1 * (i // 19) + 0.05, 1.0)) for i in range(MAX_PIECES + 20)]).pieces
    assert len(pieces) == MAX_PIECES
    assert min(piece.min() for piece in pieces) == pytest.approx(0.0, abs=1e-4)
    assert max(piece[:, 0].max() for piece in pieces) == pytest.approx(1.85, abs=1e-3)


def test_every_hollow_part_of_many_stays_open():
    rings = []
    for index in range(40):
        ring = trimesh.creation.annulus(r_min=0.08, r_max=0.1, height=0.1, sections=24)
        ring.apply_translation((0.25 * (index % 8), 0.25 * (index // 8), 0.0))
        rings.append(ring)
    found = cut(rings)
    assert found.concave == 40
    assert len(found.pieces) > 128
    assert not any(inside(ring.bounds.mean(axis=0), found.pieces) for ring in rings)


def test_thousands_of_pieces_are_joined_only_with_their_neighbors():
    boxes = []
    for index in range(4800):
        row, column, layer = index // 240, index // 12 % 20, index % 12
        box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
        box.apply_translation((0.3 * column, 0.3 * row, 0.11 * layer))
        boxes.append(box)
    found = cut(boxes)
    assert len(found.pieces) <= 512
    assert all(np.ptp(piece, axis=0)[:2].max() < 0.11 for piece in found.pieces)


@pytest.mark.parametrize(("side", "limit"), [(0.1, 0.003), (1.0, 0.02), (5.0, 0.03)])
def test_error_limit_grows_with_the_mesh_up_to_30_mm(side: float, limit: float):
    assert error_limit(side) == pytest.approx(limit)


def test_a_round_piece_keeps_its_size_with_few_corners():
    ball = trimesh.creation.icosphere(subdivisions=5, radius=0.5)
    (piece,) = cut([ball]).pieces
    planes = ConvexHull(piece).equations
    assert len(piece) <= 512
    assert (ball.vertices @ planes[:, :3].T + planes[:, 3]).max() <= 0.25 * error_limit(1.0)


def test_a_very_dense_round_mesh_is_cut_in_little_memory():
    ring = trimesh.creation.torus(0.6, 0.2, major_sections=1000, minor_sections=500)
    pieces = cut([ring]).pieces
    assert not inside((0.0, 0.0, 0.0), pieces)
    assert inside((0.6, 0.0, 0.0), pieces)


def test_thousands_of_loose_triangles_are_joined_in_seconds():
    corners = np.random.default_rng(0).random((12000, 3))
    begin = time.monotonic()
    pieces = cut([trimesh.Trimesh(corners, np.arange(len(corners)).reshape(-1, 3), process=False)]).pieces
    assert len(pieces) <= MAX_PIECES
    assert time.monotonic() - begin < 60.0


def test_a_thin_round_plate_keeps_its_thickness():
    plate = trimesh.creation.cylinder(radius=0.7, height=0.002, sections=600)
    plate.apply_transform(trimesh.transformations.rotation_matrix(0.7, (1.0, 0.3, 0.2)))
    (piece,) = cut([plate]).pieces
    assert len(piece) <= 512
    assert ConvexHull(piece).volume > 0.6 * plate.volume


def test_a_mug_keeps_its_hollow_and_its_handle():
    pieces = cut([mug()]).pieces
    assert not inside((0.0, 0.0, 0.02), pieces)
    assert not inside((0.06, 0.0, 0.0), pieces)
    assert inside((0.0375, 0.0, 0.03), pieces)
    assert inside((0.085, 0.0, 0.0), pieces)


def test_a_joined_arch_stays_open_when_exact_and_is_filled_when_simple(tmp_path: Path):
    path = export(tmp_path / "arch.glb", trimesh.creation.annulus(r_min=0.5, r_max=0.6, height=0.4, sections=48))
    exact, simple = (hulls.shaped(path, shape).pieces for shape in (Shape.EXACT, Shape.SIMPLE))
    assert not inside((0.0, 0.0, 0.0), exact)
    assert inside((0.0, 0.0, 0.0), simple)
    assert len(simple) == 1


def test_a_ring_without_a_bottom_keeps_its_opening():
    ring = trimesh.creation.annulus(r_min=0.12, r_max=0.18, height=0.03, sections=32)
    seat = trimesh.Trimesh(ring.vertices, ring.faces[ring.face_normals[:, 2] > -0.5], process=False)
    pieces = cut([seat]).pieces
    assert not inside((0.0, 0.0, 0.0), pieces)
    assert inside((0.15, 0.0, 0.0), pieces)


def test_the_inside_of_a_bowl_is_not_filled_by_its_collar():
    outer = trimesh.creation.cylinder(radius=0.2, height=0.2, sections=32)
    shell = outer.faces[outer.face_normals[:, 2] < 0.5]
    collar = trimesh.creation.cylinder(radius=0.15, height=0.04, sections=32)
    collar.apply_translation((0.0, 0.0, 0.08))
    band = trimesh.Trimesh(collar.vertices, collar.faces[np.abs(collar.face_normals[:, 2]) < 0.5][:, ::-1], process=False)
    lid = box((-0.1, 0.22, 0.0), (0.1, 0.25, 0.4))
    pieces = cut([trimesh.Trimesh(outer.vertices, shell, process=False), band, lid]).pieces
    assert not inside((0.0, 0.0, 0.08), pieces)
    assert not inside((0.0, 0.0, 0.0), pieces)


def test_pinholes_do_not_cost_the_shape():
    ring = trimesh.creation.annulus(r_min=0.4, r_max=0.5, height=0.5, sections=64).subdivide()
    inner = np.flatnonzero(np.linalg.norm(ring.triangles_center[:, :2], axis=1) < 0.41)
    holed = trimesh.Trimesh(ring.vertices, np.delete(ring.faces, inner[:: len(inner) // 12], axis=0), process=False)
    pieces = cut([holed]).pieces
    assert not inside((0.0, 0.0, 0.0), pieces)
    assert not inside((0.3, 0.0, 0.1), pieces)
    assert inside((0.45, 0.0, 0.1), pieces)


def test_cutting_twice_gives_the_same_pieces():
    first, second = cut([mug()]).pieces, cut([mug()]).pieces
    assert len(first) == len(second)
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))


def test_pieces_are_kept_by_content_and_not_by_place(tmp_path: Path):
    here = export(tmp_path / "a.stl", *table())
    there = tmp_path / "elsewhere" / "b.stl"
    there.parent.mkdir()
    there.write_bytes(here.read_bytes())
    os.utime(there, (1.0, 1.0))
    kept = hulls.store(here, Shape.EXACT)
    assert hulls.find(there) == kept
    assert hulls.find(there, Shape.SIMPLE) is None
    export(there, box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
    assert hulls.find(there) is None


def test_gltf_buffers_belong_to_the_key(tmp_path: Path):
    model = tmp_path / "model.gltf"
    for name, data in trimesh.Scene(table()).export(file_type="gltf").items():
        (tmp_path / name).write_bytes(data)
    before = hulls.key(model)
    buffer = next(tmp_path.glob("*.bin"))
    buffer.write_bytes(buffer.read_bytes()[::-1] + b"0")
    assert hulls.key(model) != before


def test_pieces_beside_the_mesh_are_used_until_the_mesh_changes(tmp_path: Path):
    mesh = export(tmp_path / "table.stl", *table())
    beside = hulls.store(mesh, Shape.EXACT, hulls.shipped(mesh))
    assert hulls.find(mesh) == beside
    export(mesh, box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
    assert hulls.find(mesh) is None


@pytest.mark.parametrize("damage", [lambda text: text[: len(text) // 2], lambda text: text.replace(f"arena-hulls/{hulls.VERSION}", "arena-hulls/1"), lambda _: ""])
def test_half_written_and_foreign_pieces_are_cut_again(tmp_path: Path, damage):
    mesh = export(tmp_path / "table.stl", *table())
    kept = hulls.store(mesh, Shape.EXACT)
    kept.write_text(damage(kept.read_text()))
    assert hulls.find(mesh) is None
    assert hulls.store(mesh, Shape.EXACT) == kept
    assert len(hulls.read(kept).pieces) == 5


def test_two_writers_of_one_mesh_leave_one_whole_file(tmp_path: Path, data_dir: Path):
    mesh = export(tmp_path / "table.stl", *table())
    threads = [threading.Thread(target=hulls.store, args=(mesh, Shape.EXACT)) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [path.name for path in hulls.cache_dir().iterdir()] == [f"{hulls.key(mesh)}.obj"]
    assert len(hulls.pieces(mesh).pieces) == 5


def test_clean_drops_only_what_nobody_read_for_a_month(tmp_path: Path):
    kept, stale = (hulls.store(export(tmp_path / f"{size}.stl", box((0.0, 0.0, 0.0), (size, 1.0, 1.0))), Shape.EXACT) for size in (1.0, 2.0))
    os.utime(stale, (0.0, 0.0))
    assert hulls.clean() == 1
    assert kept.is_file() and not stale.exists()


def test_stored_pieces_are_an_obj_other_tools_read(tmp_path: Path):
    kept = hulls.store(export(tmp_path / "table.stl", *table()), Shape.EXACT)
    loaded = trimesh.load(str(kept), force="mesh")
    assert loaded.volume == pytest.approx(sum(mesh.volume for mesh in table()), rel=1e-3)


def bad_meshes() -> dict[str, trimesh.Trimesh]:
    solid = box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    crossed = trimesh.util.concatenate([solid, box((0.5, 0.5, 0.5), (1.5, 1.5, 1.5))])
    return {
        "open": trimesh.Trimesh(solid.vertices, solid.faces[:-2], process=False),
        "inside_out": trimesh.Trimesh(solid.vertices, solid.faces[:, ::-1], process=False),
        "self_intersecting": crossed,
        "millimeters": trimesh.Trimesh(solid.vertices * 1000.0, solid.faces, process=False),
        "flat": trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]], process=False),
        "line": trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]], process=False),
    }


@pytest.mark.parametrize("kind", sorted(bad_meshes()))
def test_a_bad_mesh_still_collides(tmp_path: Path, kind: str):
    mesh = bad_meshes()[kind]
    path = tmp_path / f"{kind}.stl"
    mesh.export(str(path))
    assert hulls.prepare([path]) == {}
    points = np.concatenate(hulls.pieces(path).pieces)
    side = np.ptp(mesh.vertices, axis=0).max()
    assert points.min(axis=0) == pytest.approx(mesh.vertices.min(axis=0), abs=0.005 * side)
    assert points.max(axis=0) == pytest.approx(mesh.vertices.max(axis=0), abs=0.005 * side)


def test_an_empty_file_is_named_and_the_others_are_cut(tmp_path: Path):
    good, empty = export(tmp_path / "table.stl", *table()), tmp_path / "empty.obj"
    empty.write_text("# nothing\n")
    lines: list[str] = []
    assert list(hulls.prepare([empty, good], report=lines.append)) == [empty]
    assert hulls.find(good) is not None
    assert any("empty.obj" in line and "no collision shape" in line for line in lines)
    assert hulls.prepare([good], report=lines.append) == {}


def test_a_cutter_that_dies_costs_its_mesh_only_the_exact_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mesh = export(tmp_path / "table.stl", *table())
    fake = tmp_path / "python"
    fake.write_text("#!/bin/sh\nread line\nkill -9 $$\n")
    fake.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(fake))
    assert hulls.prepare([mesh]) == {}
    found = hulls.pieces(mesh)
    assert len(found.pieces) == 1
    assert found.method.startswith("fallback") and "died" in found.method
    assert hulls.find(mesh) is None
    monkeypatch.undo()
    monkeypatch.setenv("ARENA_DATA_DIR", str(tmp_path / "data"))
    assert hulls.prepare([mesh]) == {}
    assert len(hulls.pieces(mesh).pieces) == 5
    assert not hulls.fallback(mesh).exists()


def test_a_part_that_crashes_the_cutter_is_cut_another_way(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ring = trimesh.creation.annulus(r_min=0.3, r_max=0.4, height=0.2)
    ring.apply_translation((2.0, 0.0, 0.5))
    mesh = export(tmp_path / "table.stl", *table(), ring)
    crashing = tmp_path / "crashing"
    crashing.mkdir()
    (crashing / "sitecustomize.py").write_text("import os, signal, coacd\nreal = coacd.run_coacd\ncoacd.run_coacd = lambda *args, pca=False, **options: real(*args, **options) if pca else os.kill(os.getpid(), signal.SIGSEGV)\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(crashing), *sys.path]))
    lines: list[str] = []
    assert hulls.prepare([mesh], report=lines.append) == {}
    found = hulls.pieces(mesh)
    assert found.method == "cut, 1 part(s) cut another way after a crash"
    assert hulls.find(mesh) is not None
    assert not inside((2.0, 0.0, 0.5), found.pieces)
    assert inside((0.6, 0.4, 0.72), found.pieces) and not inside((0.6, 0.4, 0.3), found.pieces)
    assert any("crashed" in line for line in lines)


def test_a_failed_cut_is_never_kept_as_the_exact_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mesh = export(tmp_path / "table.stl", *table())
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "sitecustomize.py").write_text("import sys\nsys.modules['fast_simplification'] = None\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(broken), *sys.path]))
    lines: list[str] = []
    assert hulls.prepare([mesh], report=lines.append) == {}
    assert hulls.find(mesh) is None
    assert hulls.pieces(mesh).method.startswith("fallback")
    assert any("cut again at the next start" in line for line in lines)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(sys.path))
    assert hulls.missing([mesh], retry=False) == []
    assert hulls.prepare([mesh]) == {}
    assert hulls.pieces(mesh).method == "cut"


def bundle(folder: Path, collision: str = "exact") -> Path:
    sdf = folder / f"{folder.name}.sdf"
    sdf.mkdir(parents=True)
    export(sdf / f"{folder.name}.stl", *table())
    (sdf / f"{folder.name}.sdf").write_text(f"<sdf version='1.9'><model name='m'><link name='l'><collision name='c'><geometry><mesh><uri>{folder.name}.stl</uri></mesh></geometry></collision></link></model></sdf>")
    (folder / "annotation.yaml").write_text(f"name: {folder.name}\ncollision: {collision}\n")
    return sdf / f"{folder.name}.stl"


def test_shipped_pieces_are_used_without_cutting_until_the_mesh_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    exact, simple = bundle(tmp_path / "db" / "desk"), bundle(tmp_path / "db" / "stool", "simple")
    with hulls.shipping(False):
        assert hulls.ship([tmp_path / "db"]) == []
    assert sorted(hulls.ship([tmp_path / "db"])) == sorted([hulls.shipped(exact), hulls.shipped(simple)])
    assert hulls.ship([tmp_path / "db"]) == []
    monkeypatch.setenv("ARENA_DATA_DIR", str(tmp_path / "other"))
    assert hulls.find(exact) == hulls.shipped(exact)
    assert hulls.find(simple) is None
    assert hulls.find(simple, hulls.Shape.SIMPLE) == hulls.shipped(simple)
    export(exact, *table()[:2])
    assert hulls.find(exact) is None


def test_a_broken_model_does_not_stop_the_others(tmp_path: Path):
    good, bad = bundle(tmp_path / "db" / "desk"), bundle(tmp_path / "db" / "stool")
    bad.with_suffix(".sdf").write_text("<sdf><model>")
    lines: list[str] = []
    assert hulls.ship([tmp_path / "db"], lines.append) == [hulls.shipped(good)]
    assert any("stool.sdf" in line for line in lines)


def test_the_worker_answers_one_line_per_mesh(tmp_path: Path):
    mesh = export(tmp_path / "table.stl", *table())
    done = subprocess.run([sys.executable, "-m", "arena_assets.hulls"], input=f"exact\t0\t{mesh}\nexact\t0\t{tmp_path}/none.stl\n", text=True, capture_output=True, check=True, env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)})
    first, second = done.stdout.splitlines()
    assert first == "ok"
    assert second.startswith("FileNotFoundError")


def test_a_digest_is_kept_for_the_next_process_until_the_file_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_dir: Path):
    mesh, index = tmp_path / "mesh.obj", data_dir / "cache" / "digests.tsv"
    mesh.write_text("first")
    first = hulls.content_digest([mesh])
    assert not index.exists()
    now = time.time_ns()
    monkeypatch.setattr(time, "time_ns", lambda: now + 10 * 10**9)
    assert hulls.content_digest([mesh]) == first
    digest, stamp, path = index.read_text().rstrip("\n").split("\t")
    assert path == str(mesh)

    index.write_text(f"{'0' * 64}\t{stamp}\t{path}\n")
    script = "import sys, pathlib; from arena_assets import hulls; print(hulls.content_digest([pathlib.Path(sys.argv[1])]))"

    def next_process() -> str:
        return subprocess.run([sys.executable, "-c", script, str(mesh)], capture_output=True, text=True, check=True).stdout.strip()

    assert next_process() != first
    date = mesh.stat().st_mtime_ns
    mesh.write_text("other")
    os.utime(mesh, ns=(date, date))
    other = next_process()
    assert other == hulls.content_digest([mesh]) != first
    mesh.write_text("first")
    assert next_process() == first
