"""Cut a mesh into convex collision pieces that stay within an error limit in meters."""

from __future__ import annotations

import contextlib
import functools
import heapq
import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import fast_simplification
import numpy as np
import shapely
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, KDTree, QhullError

from arena_assets.utils.mesh_io import load_in_meters

_TOLERANCE = 0.002
_WELD = 0.05
_TOP_COVER = 0.9
_OPENING = 0.25
_TINY = 10.0
_MERGE_NEIGHBORS = 12
_FACE_CHUNK = 4096
_CORNERS = (16, 32, 64, 128, 256, 512)
_SLACK = 0.2
_THIN = 0.1
_SEEN = 0.5
_HULL_CORNERS = 4096
_DIRECTION_CHUNK = 64
_CUT_FACES = (5000, 20_000)
_RETRIED_FACES = (1.0, 0.9, 0.5)
_RETRIED_LOSS = 2.0
_GAP_SAMPLES = 2000
_SURFACE_SAMPLES = 20_000
_CONCAVITY = (0.02, 1.0)
_SEARCH = {"mcts_iterations": 60, "mcts_nodes": 10, "mcts_max_depth": 2, "resolution": 1000}
_CLOSED = {**_SEARCH, "preprocess_mode": "off"}
_OPEN = {**_SEARCH, "mcts_iterations": 10, "mcts_max_depth": 1, "preprocess_mode": "on"}
_REMESH = (20, 50)
_OPEN_EDGES = 0.01

LIMIT_SHARE = 0.02
LIMIT_RANGE = (0.003, 0.03)
MAX_PIECES = 512


class Crashed(RuntimeError):
    """The decomposition of one part ended its process."""


@dataclass(frozen=True)
class Cut:
    """Convex pieces as corner points, how many parts of the mesh went through the decomposition, and how many of them crashed it and were cut in another way."""

    pieces: list[np.ndarray]
    concave: int
    crashed: int = 0


def error_limit(side: float) -> float:
    """How far a piece may lie off the mesh, in meters: 2 % of the longest side between 3 and 30 mm."""
    return float(np.clip(LIMIT_SHARE * side, *LIMIT_RANGE))


@functools.cache
def _coacd() -> ModuleType:
    import coacd

    coacd.set_log_level("error")
    return coacd


def _welded(mesh: trimesh.Trimesh, gap: float) -> trimesh.Trimesh:
    """The bare triangles of mesh with vertices up to gap apart made one."""

    pairs = KDTree(mesh.vertices).query_pairs(gap, output_type='ndarray')
    count = len(mesh.vertices)
    _, cluster = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), shape=(count, count)), directed=False)
    _, first = np.unique(cluster, return_index=True)
    welded = trimesh.Trimesh(mesh.vertices[first], cluster[mesh.faces], process=False)
    welded.update_faces(welded.nondegenerate_faces())
    welded.update_faces(welded.unique_faces())
    return welded


@dataclass(frozen=True)
class _Hole:
    """A flat boundary loop: its vertices, the normal of the face it lacks, and how far the faces at its rim lead along that normal, 1 for an opening seen from outside and -1 for a missing side."""

    loop: list[int]
    normal: np.ndarray
    lead: float


def _holes(part: trimesh.Trimesh, tolerance: float) -> list[_Hole]:
    border = trimesh.grouping.group_rows(part.edges_sorted, require_count=1)
    edges = part.edges[border]
    inward = part.triangles_center[part.edges_face[border]] - part.vertices[edges].mean(axis=1)
    leads = dict(zip(map(tuple, edges[:, ::-1].tolist()), inward / np.maximum(np.linalg.norm(inward, axis=1), 1e-12)[:, None], strict=True))
    following: dict[int, list[int]] = {}
    for start, end in edges.tolist():
        following.setdefault(end, []).append(start)
    holes = []
    while following:
        loop = [next(iter(following))]
        while loop[-1] in following:
            onward = following[loop[-1]]
            loop.append(onward.pop())
            if not onward:
                del following[loop[-2]]
            if loop[-1] == loop[0]:
                break
        if loop[-1] != loop[0] or len(loop) < 4:
            continue
        rim = part.vertices[loop[:-1]]
        center = rim.mean(axis=0)
        normal = np.cross(rim - center, np.roll(rim, -1, axis=0) - center).sum(axis=0)
        length = np.linalg.norm(normal)
        if length > 0.0 and np.abs((rim - center) @ normal).max() <= tolerance * length:
            normal = normal / length
            holes.append(_Hole(loop[:-1], normal, float(np.mean([leads[edge] @ normal for edge in itertools.pairwise(loop)]))))
    return holes


def _opening(part: trimesh.Trimesh, hole: _Hole, tolerance: float) -> bool:
    """True for a hole that belongs to the shape: wider than a pinhole, with a rim that leads on in front of it."""
    return hole.lead > _OPENING and np.ptp(part.vertices[hole.loop], axis=0).max() > _TINY * tolerance


def _nested(part: trimesh.Trimesh, holes: Sequence[_Hole], tolerance: float) -> dict[int, list[int]]:
    """Holes to fill as index of the outer rim, each with the rims inside it: what a ring open on one side leaves is one gap, not two."""
    rims = [part.vertices[hole.loop] for hole in holes]
    inner: dict[int, int] = {}
    for index, inside in enumerate(holes):
        for other, outside in enumerate(holes):
            normal, facing = inside.normal, outside.normal
            if index == other or normal @ facing > -0.99 or np.abs((rims[index] - rims[other].mean(axis=0)) @ facing).max() > 2.0 * tolerance:
                continue
            across = np.linalg.svd(facing[None])[2][1:]
            outline, hole = (shapely.Polygon(rim @ across.T) for rim in (rims[other], rims[index]))
            if outline.is_valid and hole.is_valid and outline.contains(hole):
                inner[index] = other
    return {index: [hole for hole, outer in inner.items() if outer == index] for index in range(len(holes)) if index not in inner}


def _closed(part: trimesh.Trimesh, tolerance: float) -> trimesh.Trimesh:
    """part with its flat holes filled, except openings whose rim leads on in front of them and the open top of a container: one with depth below it and a bottom."""
    if part.is_watertight:
        return part
    holes = _holes(part, tolerance)
    bottomless = any(hole.normal[2] < -0.5 and not _opening(part, hole, tolerance) for hole in holes)
    faces = [np.asarray(part.faces)]
    for index, inner in _nested(part, holes, tolerance).items():
        loop, normal = holes[index].loop, holes[index].normal
        rim = part.vertices[loop]
        if _opening(part, holes[index], tolerance) or (normal[2] > 0.5 and not bottomless and rim[:, 2].min() - part.bounds[0][2] > _TINY * tolerance):
            continue
        center = rim.mean(axis=0)
        across = np.linalg.svd(normal[None])[2][1]
        axes = np.column_stack([across, np.cross(normal, across)])
        corners = [*loop, *(vertex for hole in inner for vertex in holes[hole].loop)]
        flat = (part.vertices[corners] - center) @ axes
        outline = shapely.Polygon((rim - center) @ axes, [(part.vertices[holes[hole].loop] - center) @ axes for hole in inner])
        if not outline.is_valid:
            continue
        for triangle in shapely.orient_polygons(shapely.get_parts(shapely.constrained_delaunay_triangles(outline))):
            faces.append(np.array([[corners[int(np.linalg.norm(flat - corner, axis=1).argmin())] for corner in shapely.get_coordinates(triangle)[:3]]]))
    return trimesh.Trimesh(np.asarray(part.vertices), np.concatenate(faces), process=False)


def _outward(parts: Sequence[trimesh.Trimesh]) -> bool:
    """False when the faces of parts point inward, by the volume they enclose around the middle of each."""
    return sum(float((((part.triangles_center - part.bounds.mean(axis=0)) * part.face_normals).sum(axis=1) * part.area_faces).sum()) for part in parts) >= 0.0


def _solids(meshes: Sequence[trimesh.Trimesh], tolerance: float) -> list[trimesh.Trimesh]:
    """The connected parts of meshes with their faces outward and their holes filled."""
    parts = [part for mesh in meshes for part in _welded(mesh, _WELD * tolerance).split(only_watertight=False, repair=False)]
    if not _outward(parts):
        for part in parts:
            part.invert()
    return [_closed(part, tolerance) for part in parts]


def _facing(part: trimesh.Trimesh) -> np.ndarray:
    """Sum of the face normals of part, weighted by area."""
    return (part.face_normals * part.area_faces[:, None]).sum(axis=0)


def _solid(points: np.ndarray, normal: np.ndarray, tolerance: float) -> list[np.ndarray]:
    """points as one piece, flat ones given a thickness of tolerance against normal, none when they are a mere line."""
    _, _, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=len(points) < 3)
    _, width, thickness = np.ptp(points @ axes.T, axis=0)
    if width <= _WELD * tolerance:
        return []
    if thickness >= tolerance / 2:
        return [points]
    return [np.concatenate([points, points - tolerance * axes[2] * (1.0 if axes[2] @ normal >= 0.0 else -1.0)])]


def _convex(part: trimesh.Trimesh, hull: ConvexHull, tolerance: float) -> bool:
    """True when every face of part lies on its hull, faces may be missing anywhere but on top."""
    thin = _thinned(part, _CUT_FACES[0])
    faces = np.flatnonzero(thin.area_faces > tolerance**2)
    if thin.area_faces[faces].sum() < _SEEN * thin.area:
        return False
    offsets = (thin.face_normals * thin.triangles_center).sum(axis=1)
    outline = hull.points[hull.vertices].T
    for chunk in np.array_split(faces, len(faces) // _FACE_CHUNK + 1):
        if ((thin.face_normals[chunk] @ outline).max(axis=1) - offsets[chunk]).max(initial=0.0) > tolerance:
            return False
    if part.is_watertight or part.extents[:2].min() < _TINY * tolerance:
        return True
    corners = hull.points[hull.simplices]
    areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2.0
    top = (np.maximum(hull.equations[:, 2], 0.0) * areas).sum()
    return (np.maximum(part.face_normals[:, 2], 0.0) * part.area_faces).sum() > _TOP_COVER * top


def _merged_pieces(pieces: list[np.ndarray], limit: int) -> list[np.ndarray]:
    """pieces joined pair by pair, the pair of near neighbors whose common hull adds the least volume first, until limit are left."""

    count = len(pieces)
    hulls = {index: ConvexHull(points) for index, points in enumerate(pieces)}
    lows, highs = np.full((2, 2 * count, 3), np.inf)
    for index, points in enumerate(pieces):
        lows[index], highs[index] = points.min(axis=0), points.max(axis=0)
    costs: list[tuple[float, int, int]] = []
    weighed: set[tuple[int, int]] = set()

    def weigh(index: int) -> None:
        gaps = np.linalg.norm(np.maximum(0.0, np.maximum(lows[index] - highs, lows - highs[index])), axis=1)
        gaps[index] = np.inf
        for other in np.argsort(gaps, kind="stable")[:_MERGE_NEIGHBORS].tolist():
            pair = (min(index, other), max(index, other))
            if other not in hulls or other == index or pair in weighed:
                continue
            weighed.add(pair)
            joint = ConvexHull(np.concatenate([hulls[index].points, hulls[other].points]))
            heapq.heappush(costs, (joint.volume - hulls[index].volume - hulls[other].volume, *pair))

    for index in range(count):
        weigh(index)
    for index in range(count, 2 * count - limit):
        first = second = -1
        while first not in hulls or second not in hulls:
            _, first, second = heapq.heappop(costs)
        points = np.concatenate([hulls.pop(first).points, hulls.pop(second).points])
        lows[[first, second]] = np.inf
        points = points[ConvexHull(points).vertices]
        hulls[index] = ConvexHull(points)
        lows[index], highs[index] = points.min(axis=0), points.max(axis=0)
        weigh(index)
    return [hull.points for hull in hulls.values()]


@functools.cache
def _directions(count: int) -> np.ndarray:
    """count unit vectors spread evenly over the sphere."""
    index = np.arange(count) + 0.5
    height = 1.0 - 2.0 * index / count
    turn = np.pi * (1.0 + 5.0**0.5) * index
    return np.column_stack([np.sqrt(1.0 - height**2) * np.cos(turn), np.sqrt(1.0 - height**2) * np.sin(turn), height])


def _outermost(points: np.ndarray, count: int) -> np.ndarray:
    """The points that lie farthest out in count evenly spread directions."""
    chunks = np.array_split(_directions(count), count // _DIRECTION_CHUNK + 1)
    return points[np.unique(np.concatenate([(chunk @ points.T).argmax(axis=1) for chunk in chunks]))]


def _hull(points: np.ndarray) -> ConvexHull:
    """Hull of points, joggled when they are flat, of the outermost ones only when it has thousands of corners."""
    try:
        hull = ConvexHull(points)
    except QhullError:
        return ConvexHull(points, qhull_options="QJ")
    if len(hull.vertices) <= _HULL_CORNERS:
        return hull
    return ConvexHull(_outermost(hull.points[hull.vertices], _HULL_CORNERS))


def _thickness(hull: ConvexHull) -> float:
    """Smallest distance between a face of hull and the corner opposite."""
    corners = hull.points[hull.vertices]
    return float((-(corners @ hull.equations[:, :3].T + hull.equations[:, 3])).max(axis=0).min())


def trimmed(points: np.ndarray, slack: float) -> np.ndarray:
    """Corners of the hull of points, only its outermost in evenly spread directions when none of the others lies more than slack, or a fifth of its thickness, outside them, 512 at most."""
    hull = _hull(points)
    points = hull.points[hull.vertices]
    if len(points) <= _CORNERS[0]:
        return points
    slack = min(slack, _SLACK * _thickness(hull))
    few = points
    for most in _CORNERS:
        if len(points) <= most:
            return points
        few = _outermost(points, most)
        if len(few) > 3 and (points @ (planes := _hull(few).equations)[:, :3].T + planes[:, 3]).max() <= slack:
            return few
    return few if _thickness(_hull(few)) > 0.5 * _thickness(hull) else points


def _overhang(part: trimesh.Trimesh, hull: ConvexHull) -> float:
    """How far the hull stands off the surface of part, the farthest 1 % of its samples left out."""
    shell = trimesh.Trimesh(hull.points, hull.simplices, process=False)
    samples = trimesh.sample.sample_surface(shell, _GAP_SAMPLES, seed=0)[0]
    surface, faces = trimesh.sample.sample_surface(part, _SURFACE_SAMPLES, seed=0)[:2]
    _, nearest = KDTree(surface).query(samples)
    closest = trimesh.triangles.closest_point(part.triangles[faces[nearest]], samples)
    return float(np.percentile(np.linalg.norm(closest - samples, axis=1), 99))


def _thinned(part: trimesh.Trimesh, faces: int) -> trimesh.Trimesh:
    if len(part.faces) <= faces:
        return part
    points, triangles = fast_simplification.simplify(np.asarray(part.vertices, np.float64), np.asarray(part.faces, np.int32), target_count=faces)[:2]
    return trimesh.Trimesh(points, triangles)


def _uncovered(points: np.ndarray, pieces: Sequence[np.ndarray]) -> float:
    """How far points lie outside of all pieces, the farthest one."""
    outside = np.full(len(points), np.inf)
    for piece in pieces:
        if len(piece) < 4:
            continue
        planes = _hull(piece).equations
        outside = np.minimum(outside, (points @ planes[:, :3].T + planes[:, 3]).max(axis=1))
    return float(outside.max(initial=0.0))


def _nearly_closed(part: trimesh.Trimesh) -> bool:
    """True when at most 1 % of the edges of part border a hole."""
    return len(trimesh.grouping.group_rows(part.edges_sorted, require_count=1)) <= _OPEN_EDGES * len(part.edges_unique)


def _remeshed(part: trimesh.Trimesh, limit: float) -> dict[str, object]:
    """Have CoACD close part first, on voxels of two thirds of limit as far as its range allows."""
    return {**_OPEN, "preprocess_resolution": int(np.clip(3.0 * part.extents.max() / limit, *_REMESH))}


def decompose_part(vertices: np.ndarray, faces: np.ndarray, options: dict[str, object]) -> list[np.ndarray]:
    """Corner points of the convex pieces CoACD cuts one part into."""
    coacd = _coacd()
    return [np.asarray(points) for points, _ in coacd.run_coacd(coacd.Mesh(vertices, faces), **options)]


def _decomposed(part: trimesh.Trimesh, limit: float, most: int, run: Callable[..., list[np.ndarray]]) -> tuple[list[np.ndarray], bool]:
    """Corner points of the convex pieces, as many as limit takes and `most` allows, that follow the surface of one concave part, thinned as far as nothing of it gets lost, and whether a cut of it crashed."""
    options = {
        "threshold": float(np.clip(2.0 * limit / part.extents.max(), *_CONCAVITY)),
        "max_convex_hull": most,
        **(_CLOSED if _nearly_closed(part) else _remeshed(part, limit)),
    }

    def at(thin: trimesh.Trimesh, **changed: object) -> list[np.ndarray]:
        return run(np.asarray(thin.vertices, np.float64), np.asarray(thin.faces, np.int32), options | changed)

    samples = trimesh.sample.sample_surface(part, _GAP_SAMPLES, seed=0)[0]
    pieces: list[np.ndarray] = []
    try:
        for faces in _CUT_FACES:
            thin = _thinned(part, faces)
            pieces = at(thin)
            if len(thin.faces) == len(part.faces) or _uncovered(samples, pieces) <= limit:
                break
        return pieces, False
    except Crashed:
        thin = _thinned(part, _CUT_FACES[-1])
        for share in _RETRIED_FACES:
            with contextlib.suppress(Crashed):
                pieces = at(_thinned(thin, round(share * len(thin.faces))), pca=True)
                if _uncovered(samples, pieces) <= _RETRIED_LOSS * limit:
                    return pieces, True
        return [np.asarray(part.vertices)], True


def cut(meshes: Sequence[trimesh.Trimesh], limit: float | None = None, most: int = MAX_PIECES, *, decompose: bool = True, run: Callable[..., list[np.ndarray]] = decompose_part) -> Cut:
    """Convex pieces of meshes within limit of their surface: a part whose hull stays within it is one piece, any other is decomposed, or stays its hull without decompose. More than most pieces are joined where that adds the least volume."""
    corners = np.concatenate([mesh.bounds for mesh in meshes])
    side = float(np.ptp(corners, axis=0).max())
    tolerance = _TOLERANCE * side
    limit = error_limit(side) if limit is None else limit
    pieces: list[np.ndarray] = []
    concave = crashed = 0
    for closed in _solids(meshes, tolerance):
        solid = _solid(np.asarray(closed.vertices), _facing(closed), tolerance)
        if not solid:
            continue
        hull = _hull(solid[0])
        if not decompose or len(solid[0]) > len(closed.vertices) or closed.extents.max() < _TINY * tolerance or _convex(closed, hull, tolerance) or _overhang(closed, hull) <= limit:
            pieces.append(hull.points[hull.vertices])
        else:
            found, crash = _decomposed(closed, limit, most, run)
            concave, crashed = concave + 1, crashed + crash
            pieces += [solid for points in found for solid in _solid(points, _facing(closed), tolerance)]
    found = _merged_pieces(pieces, most) if len(pieces) > most else pieces
    thick = (solid for piece in found for solid in ([piece] if _thickness(_hull(piece)) > _THIN * tolerance else _solid(piece, np.zeros(3), tolerance)))
    return Cut([trimmed(solid, _SLACK * limit) for solid in thick], concave, crashed)


def load(source: Path) -> list[trimesh.Trimesh]:
    """Triangle meshes of a file in its model frame, ValueError without one."""
    loaded = load_in_meters(source)
    meshes = loaded.dump(concatenate=False) if isinstance(loaded, trimesh.Scene) else [loaded]
    meshes = [mesh for mesh in meshes if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces)]
    if not meshes:
        raise ValueError(f"{source} holds no triangle mesh")
    return meshes
