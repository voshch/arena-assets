"""Seat heights and seat placement read off a triangle mesh in the built model frame."""

from __future__ import annotations

import math
import typing

import attrs
import numpy as np
import shapely

from arena_assets.utils.logging import get_logger

if typing.TYPE_CHECKING:
    from arena_simulation_setup.utils.affordance import Footprint, Polygon, Volume

logger = get_logger("utils.affordance")

SEAT_BAND = (0.20, 0.90)
SEAT_BIN = 0.02
SEAT_WINDOW = 0.05
SEAT_GRID = 0.02
SEAT_FALLBACK = 0.45
SEAT_SIZE = 0.45


def height_map(points: np.ndarray, triangles: np.ndarray, footprint: Footprint) -> tuple[np.ndarray, np.ndarray]:
    """Cell centers on a 2 cm grid over a ((x_min, x_max), (y_min, y_max)) footprint and the top surface height at each, NaN where empty."""
    (x_min, x_max), (y_min, y_max) = footprint
    xs = np.arange(x_min + SEAT_GRID / 2, x_max, SEAT_GRID)
    ys = np.arange(y_min + SEAT_GRID / 2, y_max, SEAT_GRID)
    cells = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1)
    top = np.full((len(xs), len(ys)), np.nan)
    if len(triangles) == 0 or top.size == 0:
        return cells, top
    corners = np.asarray(points, np.float64)[np.asarray(triangles, np.int64)]
    lows, highs = corners.min(axis=1), corners.max(axis=1)
    near = (highs[:, 0] >= x_min) & (lows[:, 0] <= x_max) & (highs[:, 1] >= y_min) & (lows[:, 1] <= y_max)
    for a, b, c in corners[near]:
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1e-12:
            continue
        lo = np.minimum(np.minimum(a, b), c)
        hi = np.maximum(np.maximum(a, b), c)
        i0, i1 = np.searchsorted(xs, lo[0]), np.searchsorted(xs, hi[0], side="right")
        j0, j1 = np.searchsorted(ys, lo[1]), np.searchsorted(ys, hi[1], side="right")
        if i0 >= i1 or j0 >= j1:
            continue
        px, py = cells[i0:i1, j0:j1, 0], cells[i0:i1, j0:j1, 1]
        wa = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / det
        wb = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / det
        wc = 1.0 - wa - wb
        inside = (wa >= -1e-9) & (wb >= -1e-9) & (wc >= -1e-9)
        z = np.where(inside, wa * a[2] + wb * b[2] + wc * c[2], np.nan)
        block = top[i0:i1, j0:j1]
        top[i0:i1, j0:j1] = np.fmax(block, z)
    return cells, top


def _seat(top: np.ndarray) -> tuple[float, np.ndarray] | None:
    """Seat height: the 2 cm bin of top heights in the seat band covering the most cells, the median of the cells within 5 cm of it."""
    in_band = (top >= SEAT_BAND[0]) & (top <= SEAT_BAND[1])
    if not in_band.any():
        return None
    bins = np.floor((top[in_band] - SEAT_BAND[0]) / SEAT_BIN).astype(np.int64)
    dominant = SEAT_BAND[0] + (int(np.argmax(np.bincount(bins))) + 0.5) * SEAT_BIN
    near = in_band & (np.abs(np.nan_to_num(top, nan=-1.0) - dominant) <= SEAT_WINDOW)
    return float(np.median(top[near])), near


def surface_z(points: np.ndarray, triangles: np.ndarray, footprint: Footprint) -> float | None:
    """Seat height over an object-frame footprint, None when no seat surface lies under it."""
    _, top = height_map(points, triangles, footprint)
    seat = _seat(top)
    return None if seat is None else round(seat[0], 3)


def largest_seat(points: np.ndarray, triangles: np.ndarray) -> tuple[float, float, float] | None:
    """Center cell and height of the seat surface covering the most of the top view, None without one."""
    if len(triangles) == 0:
        return None
    lo, hi = np.asarray(points).min(axis=0), np.asarray(points).max(axis=0)
    cells, top = height_map(points, triangles, ((float(lo[0]), float(hi[0])), (float(lo[1]), float(hi[1]))))
    seat = _seat(top)
    if seat is None:
        return None
    z, near = seat
    seats = cells[near]
    x, y = seats[np.argmin(np.linalg.norm(seats - seats.mean(axis=0), axis=1))]
    return (round(float(x), 3), round(float(y), 3), round(z, 3))


VOLUME_UP = 0.95
VOLUME_FREE = 0.05
VOLUME_BIN = 0.02
VOLUME_COVER = 0.5
VOLUME_STEP = 0.01
VOLUME_TOLERANCE = 0.001
VOLUME_CIRCLE_FIT = 0.02
VOLUME_MIN_WIDTH = 0.1
VOLUME_MIN_AREA = 0.03
VOLUME_SIMPLIFY = 0.004
VOLUME_CLOSE = 0.04
VOLUME_WELD = 0.0005
VOLUME_SLIVER = 1e-6
VOLUME_SMALL = 500
VOLUME_TILED = 0.9
VOLUME_SLAB = 0.004
VOLUME_REPAIRS = 3
VOLUME_RIM = 0.02
VOLUME_BUMP = 0.01
VOLUME_PINHOLE = 0.001
VOLUME_SLIVER_PART = 1e-4
VOLUME_INSET = 0.004
VOLUME_BAND = 0.01
VOLUME_MIN_LEVEL = 0.03
VOLUME_PANEL = 0.01
VOLUME_SAME = 0.002
VOLUME_DOUBLE_SIDED = 0.8
VOLUME_LINK_REACH = 0.05
SIDE_BAND = 0.3
SIDE_START = 0.02
CHUNK = 2_000_000


def _rasterize(corners: np.ndarray, origin: tuple[float, float], shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat cell index, third coordinate and triangle index of every triangle (n, 3, 3) of (u, v, w) corners covering a cell center of the grid on origin."""
    empty = (np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int64))
    if len(corners) == 0 or shape[0] == 0 or shape[1] == 0:
        return empty
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    lo, hi = corners.min(axis=1), corners.max(axis=1)
    i0 = np.clip(np.ceil((lo[:, 0] - origin[0]) / SEAT_GRID - 1e-9), 0, shape[0]).astype(np.int64)
    i1 = np.clip(np.floor((hi[:, 0] - origin[0]) / SEAT_GRID + 1e-9) + 1, 0, shape[0]).astype(np.int64)
    j0 = np.clip(np.ceil((lo[:, 1] - origin[1]) / SEAT_GRID - 1e-9), 0, shape[1]).astype(np.int64)
    j1 = np.clip(np.floor((hi[:, 1] - origin[1]) / SEAT_GRID + 1e-9) + 1, 0, shape[1]).astype(np.int64)
    usable = np.nonzero((np.abs(det) > 1e-12) & (i1 > i0) & (j1 > j0))[0]
    if len(usable) == 0:
        return empty
    nj = j1 - j0
    count = (i1 - i0) * nj
    flats, values, owners = [], [], []
    ends = np.cumsum(count[usable])
    start = 0
    while start < len(usable):
        stop = max(int(np.searchsorted(ends, (ends[start - 1] if start else 0) + CHUNK, side="right")), start + 1)
        tri = usable[start:stop]
        per = count[tri]
        member = np.repeat(np.arange(len(tri)), per)
        offset = np.arange(int(per.sum())) - np.repeat(np.cumsum(per) - per, per)
        owner = tri[member]
        i = i0[owner] + offset // nj[owner]
        j = j0[owner] + offset % nj[owner]
        px, py = origin[0] + i * SEAT_GRID, origin[1] + j * SEAT_GRID
        ta, tb, tc, td = a[owner], b[owner], c[owner], det[owner]
        wa = ((tb[:, 1] - tc[:, 1]) * (px - tc[:, 0]) + (tc[:, 0] - tb[:, 0]) * (py - tc[:, 1])) / td
        wb = ((tc[:, 1] - ta[:, 1]) * (px - tc[:, 0]) + (ta[:, 0] - tc[:, 0]) * (py - tc[:, 1])) / td
        wc = 1.0 - wa - wb
        inside = (wa >= -1e-9) & (wb >= -1e-9) & (wc >= -1e-9)
        flats.append((i * shape[1] + j)[inside])
        values.append((wa * ta[:, 2] + wb * tb[:, 2] + wc * tc[:, 2])[inside])
        owners.append(owner[inside])
        start = stop
    return np.concatenate(flats), np.concatenate(values), np.concatenate(owners)


def _open_sides(corners: np.ndarray, lows: np.ndarray, highs: np.ndarray, x: tuple[float, float], y: tuple[float, float], floor: float, ceiling: float | None) -> list[str]:
    top = floor + min((ceiling - floor) if ceiling is not None else SIDE_BAND, SIDE_BAND)
    zs = np.arange(floor + SIDE_START + SEAT_GRID / 2, top, SEAT_GRID)
    if len(zs) == 0:
        return []
    sides = []
    for name, axis, edge, sign in (("-x", 0, x[0], -1), ("+x", 0, x[1], 1), ("-y", 1, y[0], -1), ("+y", 1, y[1], 1)):
        other = 1 - axis
        span = y if axis == 0 else x
        us = np.arange(span[0] + SEAT_GRID / 2, span[1], SEAT_GRID)
        beyond = highs[:, axis] <= edge + 0.01 if sign < 0 else lows[:, axis] >= edge - 0.01
        near = beyond & (highs[:, other] >= span[0]) & (lows[:, other] <= span[1]) & (highs[:, 2] >= zs[0]) & (lows[:, 2] <= zs[-1] + SEAT_GRID)
        flat, _, _ = _rasterize(corners[near][..., [other, 2, axis]], (float(us[0]), float(zs[0])), (len(us), len(zs)))
        if len(np.unique(flat)) / (len(us) * len(zs)) < VOLUME_COVER:
            sides.append(name)
    return sides


def _cell_intervals(corners: np.ndarray, origin: tuple[float, float], shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat cell index and conservative z range of every triangle (n, 3, 3) over every closed grid cell its xy projection meets."""
    empty = (np.zeros(0, np.int64), np.zeros(0), np.zeros(0))
    if len(corners) == 0 or shape[0] == 0 or shape[1] == 0:
        return empty
    lo, hi = corners.min(axis=1), corners.max(axis=1)
    i0 = np.floor((lo[:, 0] - origin[0]) / SEAT_GRID - 1e-7).astype(np.int64)
    i1 = np.floor((hi[:, 0] - origin[0]) / SEAT_GRID + 1e-7).astype(np.int64)
    j0 = np.floor((lo[:, 1] - origin[1]) / SEAT_GRID - 1e-7).astype(np.int64)
    j1 = np.floor((hi[:, 1] - origin[1]) / SEAT_GRID + 1e-7).astype(np.int64)
    usable = np.nonzero((i1 >= 0) & (i0 <= shape[0] - 1) & (j1 >= 0) & (j0 <= shape[1] - 1))[0]
    if len(usable) == 0:
        return empty
    i0, j0 = np.maximum(i0, 0), np.maximum(j0, 0)
    i1, j1 = np.minimum(i1, shape[0] - 1), np.minimum(j1, shape[1] - 1)
    nj = j1 - j0 + 1
    count = (i1 - i0 + 1) * nj
    flats, lows, highs = [], [], []
    ends = np.cumsum(count[usable])
    start = 0
    while start < len(usable):
        stop = max(int(np.searchsorted(ends, (ends[start - 1] if start else 0) + CHUNK // 4, side="right")), start + 1)
        tri = usable[start:stop]
        per = count[tri]
        member = np.repeat(np.arange(len(tri)), per)
        offset = np.arange(int(per.sum())) - np.repeat(np.cumsum(per) - per, per)
        owner = tri[member]
        i = i0[owner] + offset // nj[owner]
        j = j0[owner] + offset % nj[owner]
        t = corners[owner]
        x, y, z = t[..., 0], t[..., 1], t[..., 2]
        cx0, cx1 = origin[0] + i * SEAT_GRID - 1e-9, origin[0] + (i + 1) * SEAT_GRID + 1e-9
        cy0, cy1 = origin[1] + j * SEAT_GRID - 1e-9, origin[1] + (j + 1) * SEAT_GRID + 1e-9
        apart = np.zeros(len(owner), bool)
        for e in range(3):
            nx = y[:, (e + 1) % 3] - y[:, e]
            ny = x[:, e] - x[:, (e + 1) % 3]
            proj = nx[:, None] * x + ny[:, None] * y
            near = nx * np.where(nx >= 0, cx0, cx1) + ny * np.where(ny >= 0, cy0, cy1)
            far = nx * np.where(nx >= 0, cx1, cx0) + ny * np.where(ny >= 0, cy1, cy0)
            slack = 1e-9 * (np.abs(nx) + np.abs(ny))
            apart |= (proj.max(axis=1) < near - slack) | (far < proj.min(axis=1) - slack)
        ux, uy, uz = x[:, 1] - x[:, 0], y[:, 1] - y[:, 0], z[:, 1] - z[:, 0]
        vx, vy, vz = x[:, 2] - x[:, 0], y[:, 2] - y[:, 0], z[:, 2] - z[:, 0]
        gx, gy = uy * vz - uz * vy, uz * vx - ux * vz
        gz = ux * vy - uy * vx
        slanted = np.abs(gz) > 1e-6 * np.sqrt(gx * gx + gy * gy + gz * gz)
        gz = np.where(slanted, gz, 1.0)
        sx, sy = -gx / gz, -gy / gz
        base = z[:, 0] - sx * x[:, 0] - sy * y[:, 0]
        plane_lo = base + sx * np.where(sx >= 0, cx0, cx1) + sy * np.where(sy >= 0, cy0, cy1)
        plane_hi = base + sx * np.where(sx >= 0, cx1, cx0) + sy * np.where(sy >= 0, cy1, cy0)
        low = np.where(slanted, np.maximum(z.min(axis=1), plane_lo), z.min(axis=1))
        high = np.where(slanted, np.minimum(z.max(axis=1), plane_hi), z.max(axis=1))
        flats.append((i * shape[1] + j)[~apart])
        lows.append(np.minimum(low, high)[~apart])
        highs.append(np.maximum(low, high)[~apart])
        start = stop
    return np.concatenate(flats), np.concatenate(lows), np.concatenate(highs)


class _Probe:
    """Per-cell z intervals of a mesh and the free-space query of a floor level in a cell."""

    def __init__(self, cell: np.ndarray, low: np.ndarray, high: np.ndarray) -> None:
        order = np.lexsort((low, cell))
        self.cell, self.low, self.high = cell[order], low[order], high[order]
        self.z0 = float(self.low.min()) if len(self.low) else 0.0
        self.stride = (float(self.high.max()) - self.z0 + 2.0) if len(self.low) else 1.0
        self.keys = self.cell * self.stride + (self.low - self.z0)
        self.reach = np.maximum.accumulate(self.cell * self.stride + (self.high - self.z0)) if len(self.low) else self.keys

    def __call__(self, cells: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Blocked flags, floors and ceilings of floor level z in cells: blocked when an interval rises from at or below z + 1 cm to above, the floor the highest part below, the ceiling the lowest start above."""
        if len(self.keys) == 0:
            return np.zeros(len(cells), bool), z.copy(), np.full(len(cells), np.inf)
        level = z + VOLUME_STEP
        index = np.searchsorted(self.keys, cells * self.stride + np.maximum(level - self.z0, -0.5), side="right") - 1
        valid = index >= 0
        at = np.maximum(index, 0)
        valid &= self.cell[at] == cells
        reach = self.reach[at] - cells * self.stride + self.z0
        blocked = valid & (reach > level)
        floor = np.where(valid & ~blocked, np.maximum(z, reach), z)
        following = np.minimum(index + 1, len(self.keys) - 1)
        above = (index + 1 < len(self.keys)) & (self.cell[following] == cells)
        return blocked, floor, np.where(above, self.low[following], np.inf)


def _clip_plane(polygon: np.ndarray, count: np.ndarray, normal: np.ndarray, offset: float) -> tuple[np.ndarray, np.ndarray]:
    n, size, _ = polygon.shape
    slots = np.arange(size)[None, :]
    live = slots < count[:, None]
    after = (slots + 1) % np.maximum(count, 1)[:, None]
    follower = np.take_along_axis(polygon, after[..., None], axis=1)
    depth = polygon @ normal - offset
    depth_after = np.take_along_axis(depth, after, axis=1)
    inside, inside_after = depth >= 0, depth_after >= 0
    crossing = live & (inside != inside_after)
    t = np.where(crossing, depth / np.where(crossing, depth - depth_after, 1.0), 0.0)
    cut = polygon + t[..., None] * (follower - polygon)
    both = np.stack([polygon, cut], axis=2).reshape(n, 2 * size, 3)
    kept = np.stack([live & inside, crossing], axis=2).reshape(n, 2 * size)
    order = np.argsort(~kept, axis=1, kind="stable")[:, :size]
    return np.take_along_axis(both, order[..., None], axis=1), kept.sum(axis=1)


def _crossings(corners: np.ndarray, lows: np.ndarray, highs: np.ndarray, volume: Volume, tolerance: float) -> np.ndarray:
    """Lowest and highest z of the part inside the prism of every triangle crossing it."""
    (_, _), (_, _), (floor, ceiling) = volume.bbox
    z_min, z_max = floor + tolerance, ceiling - tolerance
    prism = volume.footprint.buffer(-tolerance, join_style="mitre")
    if prism.is_empty or z_min >= z_max:
        return np.zeros((0, 2))
    shapely.prepare(prism)
    x_min, y_min, x_max, y_max = prism.bounds
    near = (highs[:, 0] > x_min) & (lows[:, 0] < x_max) & (highs[:, 1] > y_min) & (lows[:, 1] < y_max) & (highs[:, 2] > z_min) & (lows[:, 2] < z_max)
    if not near.any():
        return np.zeros((0, 2))
    planes = [(np.array([0.0, 0.0, 1.0]), z_min)]
    if math.isfinite(ceiling):
        planes.append((np.array([0.0, 0.0, -1.0]), -z_max))
    candidates = corners[near]
    spans = []
    for start in range(0, len(candidates), 50_000):
        chunk = candidates[start : start + 50_000]
        polygon = np.zeros((len(chunk), 3 + len(planes), 3))
        polygon[:, :3] = chunk
        count = np.full(len(polygon), 3)
        for normal, offset in planes:
            polygon, count = _clip_plane(polygon, count, normal, offset)
        live = np.arange(polygon.shape[1])[None, :] < count[:, None]
        if not live.any():
            continue
        hulls = np.asarray(shapely.convex_hull(shapely.multipoints(polygon[..., :2][live], indices=np.repeat(np.arange(len(polygon)), count))), dtype=object)
        planar = np.asarray(shapely.area(hulls) > 1e-12)
        if not planar.all():
            flat = np.nonzero(~planar)[0]
            xy = polygon[flat][..., :2]
            member = live[flat]
            first = np.argmax(np.where(member, -xy[..., 0], -np.inf), axis=1)
            origin_point = xy[np.arange(len(flat)), first]
            reach = np.where(member, np.hypot(*(xy - origin_point[:, None]).transpose(2, 0, 1)), -1.0)
            last = np.argmax(reach, axis=1)
            hulls[flat] = shapely.linestrings(np.stack([origin_point, xy[np.arange(len(flat)), last]], axis=1))
        touching = np.nonzero(shapely.intersects(hulls, prism))[0]
        meeting = np.asarray(shapely.intersection(hulls[touching], prism), dtype=object)
        kept = (planar[touching] & (shapely.area(meeting) > 1e-12)) | (~planar[touching] & (shapely.length(meeting) > 1e-9))
        crossing = touching[kept]
        heights = polygon[crossing][..., 2]
        member = live[crossing]
        spans.append(np.column_stack([np.where(member, heights, np.inf).min(axis=1), np.where(member, heights, -np.inf).max(axis=1)]))
    return np.concatenate(spans) if spans else np.zeros((0, 2))


def _violations(corners: np.ndarray, lows: np.ndarray, highs: np.ndarray, volume: Volume, tolerance: float) -> int:
    return len(_crossings(corners, lows, highs, volume, tolerance))


@attrs.frozen(eq=False)
class Triangles:
    """Triangle corners of a mesh with their bounds, gathered once for repeated prism checks."""

    corners: np.ndarray
    lows: np.ndarray
    highs: np.ndarray

    @classmethod
    def of(cls, points: np.ndarray, triangles: np.ndarray) -> Triangles:
        corners = np.asarray(points, np.float64)[np.asarray(triangles, np.int64)].reshape(-1, 3, 3)
        return cls(corners, corners.min(axis=1), corners.max(axis=1))


def prism_violations(mesh: Triangles, volume: Volume, tolerance: float = 0.001) -> int:
    """Number of triangles meeting the open interior of the volume's prism shrunk by tolerance, open-top prisms reaching to infinity."""
    if len(mesh.corners) == 0:
        return 0
    return _violations(mesh.corners, mesh.lows, mesh.highs, volume, tolerance)


def _area_geometry(area: Footprint | Polygon | None, low: np.ndarray, high: np.ndarray) -> shapely.Polygon:
    if area is None:
        return shapely.box(float(low[0]), float(low[1]), float(high[0]), float(high[1]))
    if len(area) == 2:
        (x_min, x_max), (y_min, y_max) = area
        return shapely.box(float(x_min), float(y_min), float(x_max), float(y_max))
    return shapely.Polygon(area)


def _fit_circle(points: np.ndarray) -> tuple[float, float, float] | None:
    """Algebraic least-squares circle of points when every point is within VOLUME_CIRCLE_FIT of it."""
    design = np.column_stack([2 * points, np.ones(len(points))])
    solution = np.linalg.lstsq(design, (points**2).sum(axis=1), rcond=None)[0]
    radius_squared = solution[2] + solution[0] ** 2 + solution[1] ** 2
    if radius_squared <= 0:
        return None
    radius = math.sqrt(radius_squared)
    deviation = np.abs(np.hypot(points[:, 0] - solution[0], points[:, 1] - solution[1]) - radius)
    return None if deviation.max() > VOLUME_CIRCLE_FIT else (float(solution[0]), float(solution[1]), radius)


def _projection(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convex hulls of the xy projections of triangles snapped to 1 mm and the lowest z of each, identical and sliver projections dropped."""
    order = np.argsort(corners[..., 2].min(axis=1), kind="stable")
    corners = corners[order]
    xy = np.round(corners[..., :2] / VOLUME_TOLERANCE) * VOLUME_TOLERANCE
    cross = (xy[:, 1, 0] - xy[:, 0, 0]) * (xy[:, 2, 1] - xy[:, 0, 1]) - (xy[:, 1, 1] - xy[:, 0, 1]) * (xy[:, 2, 0] - xy[:, 0, 0])
    longest = np.max(np.hypot(*(xy - np.roll(xy, 1, axis=1)).transpose(2, 0, 1)), axis=1)
    live = (np.abs(cross) >= 2 * VOLUME_SLIVER) | (longest >= 2 * VOLUME_TOLERANCE)
    xy, lows = xy[live], corners[live][..., 2].min(axis=1)
    _, first = np.unique(xy.reshape(len(xy), 6), axis=0, return_index=True)
    first.sort()
    xy, lows = xy[first], lows[first]
    hulls = np.asarray(shapely.convex_hull(shapely.multipoints(xy.reshape(-1, 2), indices=np.repeat(np.arange(len(xy)), 3))), dtype=object)
    flat = np.asarray(shapely.area(hulls) <= 1e-12)
    if flat.any():
        edges = xy[flat]
        lengths = np.hypot(*(edges - np.roll(edges, 1, axis=1)).transpose(2, 0, 1))
        start = np.argmax(lengths, axis=1)
        ends = np.stack([edges[np.arange(len(edges)), start], edges[np.arange(len(edges)), start - 1]], axis=1)
        hulls[flat] = shapely.buffer(shapely.linestrings(ends), VOLUME_TOLERANCE / 2, cap_style="square", quad_segs=1)
    return hulls, lows


def _merged(geometries: np.ndarray) -> shapely.Geometry:
    try:
        return shapely.union_all(geometries)
    except shapely.errors.GEOSException:
        return shapely.union_all(shapely.set_precision(geometries, VOLUME_WELD))


def _reaching(corners: np.ndarray, lows: np.ndarray, highs: np.ndarray, face: shapely.Geometry, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Projections and lowest z, by ascending lowest z, of the triangles rising above the floor that meet the face."""
    x_min, y_min, x_max, y_max = shapely.bounds(face)
    near = (highs[:, 0] >= x_min) & (lows[:, 0] <= x_max) & (highs[:, 1] >= y_min) & (lows[:, 1] <= y_max) & (highs[:, 2] > floor)
    if not near.any():
        return np.zeros(0, object), np.zeros(0)
    hulls, low = _projection(corners[near])
    meeting = np.sort(shapely.STRtree(hulls).query(face, predicate="intersects"))
    return hulls[meeting], low[meeting]


def _face_union(tris: np.ndarray) -> shapely.Geometry:
    """Union of the xy projections of up-facing triangles, the boundary edges of the welded mesh built into areas when the set is large."""
    xy = tris[..., :2]
    cross = (xy[:, 1, 0] - xy[:, 0, 0]) * (xy[:, 2, 1] - xy[:, 0, 1]) - (xy[:, 1, 1] - xy[:, 0, 1]) * (xy[:, 2, 0] - xy[:, 0, 0])
    xy = xy[np.abs(cross) > 2 * VOLUME_SLIVER]
    if len(xy) == 0:
        return shapely.Polygon()
    if len(xy) <= VOLUME_SMALL:
        return shapely.union_all(shapely.polygons(np.concatenate([xy, xy[:, :1]], axis=1)))
    keys = np.round(xy.reshape(-1, 2) / VOLUME_WELD).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    ids = np.unique(np.sort(inverse.reshape(-1, 3), axis=1), axis=0)
    ids = ids[(ids[:, 0] != ids[:, 1]) & (ids[:, 1] != ids[:, 2])]
    edges = np.sort(ids[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    pairs, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[pairs[counts == 1]] * VOLUME_WELD
    if len(boundary) == 0:
        return shapely.Polygon()
    try:
        built: shapely.Geometry | None = typing.cast("shapely.Geometry", shapely.build_area(shapely.multilinestrings(np.asarray(shapely.linestrings(boundary), dtype=object))))
    except shapely.errors.GEOSException:
        built = None
    if built is not None and float(shapely.area(built)) >= VOLUME_TILED * float(np.abs(cross).sum() / 2):
        return built
    return _merged(np.asarray(shapely.polygons(np.concatenate([xy, xy[:, :1]], axis=1)), dtype=object))


def _without_pinholes(polygon: shapely.Polygon) -> shapely.Polygon:
    return shapely.Polygon(polygon.exterior, [hole for hole in polygon.interiors if shapely.Polygon(hole).area >= VOLUME_PINHOLE])


def _round(value: float) -> float:
    return round(float(value), 3) + 0.0


def place_volumes(points: np.ndarray, triangles: np.ndarray, area: Footprint | Polygon | None = None, floor: float | None = None) -> list[Volume]:
    return place_volumes_and_free_area(points, triangles, area, floor)[0]


def place_volumes_and_free_area(points: np.ndarray, triangles: np.ndarray, area: Footprint | Polygon | None = None, floor: float | None = None) -> tuple[list[Volume], float, list[str]]:
    """The volumes of place_volumes, the area in m2 of the free support cells summed over its levels and the shape (polygon or circle) of each volume. Placement volumes over an area (a footprint or convex polygon, the mesh footprint without one): the face of the supports at a height minus every triangle reaching into the free height above it, one volume per polygon, closed under the lowest surface above or open-top, with their open sides."""
    from arena_simulation_setup.utils.affordance import Volume

    points = np.asarray(points, np.float64)
    triangles = np.asarray(triangles, np.int64)
    if len(triangles) == 0:
        return [], 0.0, []
    low, high = points.min(axis=0), points.max(axis=0)
    object_floor = float(low[2]) if floor is None else floor
    zone = _area_geometry(area, low, high)
    x_min, y_min, x_max, y_max = zone.bounds
    xs = np.arange(x_min + SEAT_GRID / 2, x_max, SEAT_GRID)
    ys = np.arange(y_min + SEAT_GRID / 2, y_max, SEAT_GRID)
    if len(xs) == 0 or len(ys) == 0:
        return [], 0.0, []
    shape = (len(xs), len(ys))
    corners = points[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    norms = np.linalg.norm(normals, axis=1)
    keep = norms > 1e-12
    corners, normals, norms = corners[keep], normals[keep], norms[keep]
    label = np.zeros(len(corners), np.int8)
    label[normals[:, 2] > VOLUME_UP * norms] = 1
    label[normals[:, 2] < -VOLUME_UP * norms] = -1
    origin = (float(xs[0] - SEAT_GRID / 2), float(ys[0] - SEAT_GRID / 2))
    cell, z, owner = _rasterize(corners, (float(xs[0]), float(ys[0])), shape)
    if len(cell) == 0:
        return [], 0.0, []
    hit_label = label[owner]
    total = shape[0] * shape[1]
    top = {}
    for side in (1, -1):
        top[side] = np.full(total, -np.inf)
        np.maximum.at(top[side], cell[hit_label == side], z[hit_label == side])
    seen = (top[1] > -np.inf) | (top[-1] > -np.inf)
    sign = 1 if np.where(top[1] >= top[-1], 1, -1)[seen].sum() >= 0 else -1

    support = hit_label == sign
    s_cell, s_z, s_owner = cell[support], z[support], owner[support]
    eligible = s_z - object_floor >= VOLUME_PANEL
    s_cell, s_z, s_owner = s_cell[eligible], s_z[eligible], s_owner[eligible]
    if len(s_cell) == 0:
        return [], 0.0, []
    probe = _Probe(*_cell_intervals(corners, origin, shape))
    blocked, s_floor, s_ceiling = probe(s_cell, s_z)
    free = ~blocked & (s_ceiling - s_floor >= VOLUME_FREE) & ((s_z - object_floor >= VOLUME_MIN_LEVEL) | np.isfinite(s_ceiling))
    s_cell, s_z, s_floor, s_ceiling, s_owner = s_cell[free], s_z[free], s_floor[free], s_ceiling[free], s_owner[free]
    if len(s_cell) == 0:
        return [], 0.0, []
    opposite = hit_label == -sign
    z_low = float(z.min())
    stride = float(z.max()) - z_low + 1.0
    o_keys = np.sort(cell[opposite] * stride + (z[opposite] - z_low))
    query = s_cell * stride + (s_z - z_low)
    if len(o_keys):
        o_index = np.minimum(np.searchsorted(o_keys, query - VOLUME_SAME, side="left"), len(o_keys) - 1)
        contact = (o_keys[o_index] >= query - VOLUME_SAME) & (o_keys[o_index] <= query + VOLUME_SAME)
    else:
        contact = np.zeros(len(s_cell), bool)

    bins = np.floor(s_z / VOLUME_BIN).astype(np.int64)
    unique, counts = np.unique(bins, return_counts=True)
    size = dict(zip(unique.tolist(), counts.tolist(), strict=True))
    lows, highs = corners.min(axis=1), corners.max(axis=1)
    centers = corners.mean(axis=1)
    faced = np.nonzero(label == sign)[0]
    face_i = np.floor((centers[faced, 0] - origin[0]) / SEAT_GRID).astype(np.int64)
    face_j = np.floor((centers[faced, 1] - origin[1]) / SEAT_GRID).astype(np.int64)
    face_ok = (face_i >= 0) & (face_i < shape[0]) & (face_j >= 0) & (face_j < shape[1])
    face_cell = np.where(face_ok, face_i * shape[1] + face_j, 0)
    volumes: list[Volume] = []
    shapes: list[str] = []
    free_cells = 0
    used: set[int] = set()

    def emit(part: shapely.Polygon, source: shapely.Polygon, cells: np.ndarray, heights: np.ndarray, ceilings: np.ndarray) -> None:
        if part.area < VOLUME_MIN_AREA or part.buffer(-VOLUME_MIN_WIDTH / 2).is_empty:
            return
        inside = shapely.contains_xy(part, xs[cells // shape[1]], ys[cells % shape[1]])
        if not inside.any():
            return
        level, ceiling = float(heights[cells[inside]].max()), float(ceilings[cells[inside]].min())
        if math.isfinite(ceiling) and len(hulls):
            overhead = hull_tree.query(part.buffer(-VOLUME_TOLERANCE), predicate="intersects")
            above = hull_low[overhead]
            if (above > level + 2 * VOLUME_TOLERANCE).any():
                ceiling = min(ceiling, float(above[above > level + 2 * VOLUME_TOLERANCE].min()))
        under = shapely.contains_xy(part, face_x, face_y)
        if under.any():
            level = max(level, float(face_top[under].max()))
        circle = None
        if not part.interiors:
            ring = np.asarray(part.exterior.coords)[:-1]
            fit = _fit_circle(ring) if len(ring) >= 12 else None
            if fit is not None and 0.9 <= part.area / (math.pi * fit[2] ** 2) <= 1.1:
                radius = math.floor((source.exterior.distance(shapely.Point(fit[0], fit[1])) - VOLUME_INSET) * 1000) / 1000
                if radius >= VOLUME_MIN_WIDTH / 2:
                    circle = ((round(fit[0], 3), round(fit[1], 3)), radius)
        px_min, py_min, px_max, py_max = part.bounds
        crossed = 0
        for _ in range(VOLUME_REPAIRS):
            if ceiling - level < VOLUME_FREE:
                return
            closed = math.isfinite(ceiling)
            access = _open_sides(corners, lows, highs, (px_min, px_max), (py_min, py_max), level, ceiling if closed else None)
            if closed and not access:
                return
            heights_pair = (_round(level), _round(ceiling) if closed else math.inf)
            volume = Volume.cylinder(*circle, heights_pair, access=tuple(access)) if circle is not None else Volume.region(part, heights_pair, access=tuple(access))
            spans = _crossings(corners, lows, highs, volume, VOLUME_TOLERANCE)
            crossed = len(spans)
            if crossed == 0:
                volumes.append(volume)
                shapes.append("circle" if circle is not None else "polygon")
                return
            rim = spans[:, 1] <= level + VOLUME_RIM
            if rim.any():
                level = max(level, math.ceil(float(spans[rim, 1].max()) * 1000) / 1000)
            if (~rim).any():
                ceiling = min(ceiling, math.floor(float(spans[~rim, 0].min()) * 1000) / 1000)
        logger.warning("dropped volume over %s between %.3f and %.3f, %d triangles cross it", part.bounds, level, ceiling, crossed)

    for b in sorted(size, key=lambda b: (-(size[b] + size.get(b + 1, 0)), b)):
        if b in used:
            continue
        used.update({b - 1, b, b + 1})
        chosen = (bins == b) | (bins == b + 1)
        if contact[chosen].mean() <= VOLUME_DOUBLE_SIDED:
            chosen &= ~contact
        if not chosen.any():
            continue
        level_cells, level_z, level_ceiling, level_owner = s_cell[chosen], s_floor[chosen], s_ceiling[chosen], s_owner[chosen]
        by_height = np.argsort(level_z, kind="stable")
        heights = np.full(total, np.nan)
        ceilings = np.full(total, np.inf)
        heights[level_cells[by_height]] = level_z[by_height]
        ceilings[level_cells[by_height]] = level_ceiling[by_height]
        grid = ~np.isnan(heights)
        free_cells += int(grid.sum())
        near = np.pad(grid.reshape(shape), 1)
        grown = np.zeros(shape, bool)
        for di in range(3):
            for dj in range(3):
                grown |= near[di : di + shape[0], dj : dj + shape[1]]
        band = faced[face_ok & grown.ravel()[face_cell] & (centers[faced, 2] >= level_z.min() - VOLUME_BAND) & (centers[faced, 2] <= level_z.max() + VOLUME_BAND)]
        picked = np.union1d(band, level_owner)
        slab = np.floor(centers[picked, 2] / VOLUME_SLAB).astype(np.int64)
        wanted = np.isin(slab, np.unique(np.floor(centers[level_owner, 2] / VOLUME_SLAB).astype(np.int64)))
        face = shapely.union_all([_face_union(corners[picked[wanted & (slab == k)]]) for k in np.unique(slab[wanted])])
        face_x, face_y, face_top = centers[picked[wanted], 0], centers[picked[wanted], 1], highs[picked[wanted], 2]
        parts = [part for part in shapely.get_parts(face) if part.area >= VOLUME_SLIVER_PART]
        face = shapely.union_all(parts).simplify(VOLUME_WELD)
        if len(parts) > 1:
            tree = shapely.STRtree(parts)
            fills = [fill for fill in shapely.get_parts(face.buffer(VOLUME_CLOSE, quad_segs=4).buffer(-VOLUME_CLOSE, quad_segs=4).difference(face)) if len(tree.query(fill.buffer(VOLUME_TOLERANCE), predicate="intersects")) > 1]
            face = shapely.union_all([face, *fills])
        face = shapely.union_all([_without_pinholes(part) for part in shapely.get_parts(face) if isinstance(part, shapely.Polygon)]).intersection(zone)
        if face.is_empty:
            continue
        classes = np.where(np.isfinite(ceilings), np.round(ceilings * 100), -1)
        hulls, hull_low = _reaching(corners, lows, highs, face, max(float(heights[grid].max()), float(face_top.max())) + VOLUME_BUMP)
        hull_tree = shapely.STRtree(hulls)
        running = shapely.Polygon()
        used_up = 0
        for value in sorted(np.unique(classes[grid]), key=lambda v: math.inf if v < 0 else v):
            cells = np.nonzero(grid & (classes == value))[0]
            level, ceiling = float(heights[cells].max()), float(ceilings[cells].min())
            upto = int(np.searchsorted(hull_low, ceiling - 2 * VOLUME_TOLERANCE, side="left"))
            if upto > used_up:
                running = _merged(np.concatenate([hulls[used_up:upto], np.array([running], dtype=object)]))
                used_up = upto
            if len(cells) < VOLUME_MIN_AREA / SEAT_GRID**2 / 2:
                continue
            geometry = face.difference(shapely.buffer(running, VOLUME_INSET, quad_segs=2))
            if math.isfinite(ceiling):
                over = hulls[np.abs(hull_low - ceiling) <= VOLUME_BAND * 1.5]
                geometry = geometry.intersection(shapely.buffer(_merged(over), VOLUME_INSET, quad_segs=2) if len(over) else shapely.Polygon())
            for piece in shapely.get_parts(geometry):
                if not isinstance(piece, shapely.Polygon):
                    continue
                for part in shapely.get_parts(shapely.simplify(piece, VOLUME_SIMPLIFY, preserve_topology=True).buffer(-VOLUME_INSET, join_style="mitre")):
                    for rounded in shapely.get_parts(shapely.set_precision(part, VOLUME_TOLERANCE)):
                        if isinstance(rounded, shapely.Polygon) and not rounded.is_empty:
                            emit(rounded, piece, cells, heights, ceilings)
    return sorted(volumes, key=lambda volume: (volume.bbox[2][0], volume.bbox[0][0], volume.bbox[1][0])), free_cells * SEAT_GRID * SEAT_GRID, shapes


def capped_at_link(volume: Volume, points: np.ndarray) -> Volume:
    """An open-top volume closed at the highest vertex of the link mesh within 5 cm of its footprint, the volume itself when none rises above its floor."""
    if not volume.open_top:
        return volume
    (x_min, x_max), (y_min, y_max), (floor, _) = volume.bbox
    points = np.asarray(points, np.float64)
    near = (points[:, 0] >= x_min - VOLUME_LINK_REACH) & (points[:, 0] <= x_max + VOLUME_LINK_REACH) & (points[:, 1] >= y_min - VOLUME_LINK_REACH) & (points[:, 1] <= y_max + VOLUME_LINK_REACH)
    if not near.any() or points[near, 2].max() <= floor + VOLUME_SAME:
        return volume
    return attrs.evolve(volume, bbox=(volume.bbox[0], volume.bbox[1], (floor, _round(points[near, 2].max()))))
