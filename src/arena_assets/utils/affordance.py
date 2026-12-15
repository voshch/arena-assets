"""Seat heights and seat placement read off a triangle mesh in the built model frame."""

from __future__ import annotations

import math
import typing
from collections import deque

import attrs
import numpy as np

if typing.TYPE_CHECKING:
    from arena_simulation_setup.utils.affordance import Footprint, Volume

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
VOLUME_CLEAR = 0.03
VOLUME_MIN_LEVEL = 0.03
VOLUME_MIN_SIDE = 0.2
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


def _components(mask: np.ndarray) -> list[np.ndarray]:
    """4-connected components of a boolean grid, each as a boolean grid of the same shape."""
    seen = np.zeros_like(mask)
    found = []
    rows, cols = mask.shape
    for i, j in zip(*(axis.tolist() for axis in np.nonzero(mask)), strict=True):
        if seen[i, j]:
            continue
        seen[i, j] = True
        queue = deque([(i, j)])
        members = []
        while queue:
            a, b = queue.popleft()
            members.append((a, b))
            for na, nb in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if 0 <= na < rows and 0 <= nb < cols and mask[na, nb] and not seen[na, nb]:
                    seen[na, nb] = True
                    queue.append((na, nb))
        component = np.zeros_like(mask)
        component[tuple(np.array(members).T)] = True
        found.append(component)
    return found


def _largest_rectangle(mask: np.ndarray, minimum: int) -> tuple[int, int, int, int] | None:
    """Rows [i0, i1) and columns [j0, j1) of the largest all-true rectangle with both sides at least minimum cells, None without one."""
    heights = [0] * mask.shape[1]
    best, best_area = None, 0
    for i, row in enumerate(mask.tolist()):
        heights = [h + 1 if filled else 0 for h, filled in zip(heights, row, strict=True)]
        stack: list[tuple[int, int]] = []
        for j in range(len(heights) + 1):
            h = heights[j] if j < len(heights) else 0
            start = j
            while stack and stack[-1][1] >= h:
                begin, height = stack.pop()
                width = j - begin
                if height >= minimum and width >= minimum and height * width > best_area:
                    best, best_area = (i - height + 1, i + 1, begin, j), height * width
                start = begin
            stack.append((start, h))
    return best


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


def _round(value: float) -> float:
    return round(float(value), 3) + 0.0


def place_volumes(points: np.ndarray, triangles: np.ndarray, area: Footprint | None = None, floor: float | None = None) -> list[Volume]:
    """Placement volumes on a 2 cm grid over an area, the mesh footprint without one: free rectangles of horizontal supports at least 20 cm a side, closed under the next surface above or open-top, with their open sides."""
    from arena_simulation_setup.utils.affordance import Volume

    points = np.asarray(points, np.float64)
    triangles = np.asarray(triangles, np.int64)
    if len(triangles) == 0:
        return []
    low, high = points.min(axis=0), points.max(axis=0)
    object_floor = float(low[2]) if floor is None else floor
    (x_min, x_max), (y_min, y_max) = ((float(low[0]), float(high[0])), (float(low[1]), float(high[1]))) if area is None else area
    xs = np.arange(x_min + SEAT_GRID / 2, x_max, SEAT_GRID)
    ys = np.arange(y_min + SEAT_GRID / 2, y_max, SEAT_GRID)
    if len(xs) == 0 or len(ys) == 0:
        return []
    shape = (len(xs), len(ys))
    corners = points[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    norms = np.linalg.norm(normals, axis=1)
    keep = norms > 1e-12
    corners, normals, norms = corners[keep], normals[keep], norms[keep]
    label = np.zeros(len(corners), np.int8)
    label[normals[:, 2] > VOLUME_UP * norms] = 1
    label[normals[:, 2] < -VOLUME_UP * norms] = -1
    cell, z, owner = _rasterize(corners, (float(xs[0]), float(ys[0])), shape)
    if len(cell) == 0:
        return []
    hit_label = label[owner]
    total = shape[0] * shape[1]
    top = {}
    for side in (1, -1):
        top[side] = np.full(total, -np.inf)
        np.maximum.at(top[side], cell[hit_label == side], z[hit_label == side])
    seen = (top[1] > -np.inf) | (top[-1] > -np.inf)
    sign = 1 if np.where(top[1] >= top[-1], 1, -1)[seen].sum() >= 0 else -1

    z_low = float(z.min())
    stride = float(z.max()) - z_low + 1.0
    all_keys = cell * stride + (z - z_low)
    order = np.argsort(all_keys)
    keys, cells_sorted, z_sorted = all_keys[order], cell[order], z[order]

    def after(query_cells: np.ndarray, query_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        index = np.minimum(np.searchsorted(keys, query_cells * stride + (query_z - z_low), side="right"), len(keys) - 1)
        return (cells_sorted[index] == query_cells) & (z_sorted[index] > query_z), z_sorted[index]

    support = hit_label == sign
    s_cell, s_z = cell[support], z[support]
    eligible = s_z - object_floor >= VOLUME_MIN_LEVEL
    s_cell, s_z = s_cell[eligible], s_z[eligible]
    found, above = after(s_cell, s_z + VOLUME_SAME)
    free = ~(found & (above - s_z < VOLUME_FREE))
    s_cell, s_z = s_cell[free], s_z[free]
    if len(s_cell) == 0:
        return []
    opposite = hit_label == -sign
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
    volumes: list[Volume] = []
    used: set[int] = set()
    minimum = round(VOLUME_MIN_SIDE / SEAT_GRID)
    for b in sorted(size, key=lambda b: (-(size[b] + size.get(b + 1, 0)), b)):
        if b in used:
            continue
        used.update({b - 1, b, b + 1})
        chosen = (bins == b) | (bins == b + 1)
        if contact[chosen].mean() <= VOLUME_DOUBLE_SIDED:
            chosen &= ~contact
        if not chosen.any():
            continue
        level_cells, level_z = s_cell[chosen], s_z[chosen]
        by_height = np.argsort(level_z, kind="stable")
        heights = np.full(total, np.nan)
        heights[level_cells[by_height]] = level_z[by_height]
        grid = (~np.isnan(heights)).reshape(shape)
        for component in _components(grid):
            while (rectangle := _largest_rectangle(component, minimum)) is not None:
                i0, i1, j0, j1 = rectangle
                component[i0:i1, j0:j1] = False
                members = (np.arange(i0, i1)[:, None] * shape[1] + np.arange(j0, j1)[None, :]).ravel()
                level = float(np.median(heights[members]))
                found, ceilings = after(members, np.full(len(members), level + VOLUME_CLEAR))
                ceiling = float(np.median(ceilings[found])) if found.mean() >= VOLUME_COVER else None
                x = (float(xs[i0] - SEAT_GRID / 2), float(xs[i1 - 1] + SEAT_GRID / 2))
                y = (float(ys[j0] - SEAT_GRID / 2), float(ys[j1 - 1] + SEAT_GRID / 2))
                access = _open_sides(corners, lows, highs, x, y, level, ceiling)
                if ceiling is not None and not access:
                    continue
                volumes.append(Volume(bbox=((_round(x[0]), _round(x[1])), (_round(y[0]), _round(y[1])), (_round(level), math.inf if ceiling is None else _round(ceiling))), access=tuple(access)))
    return sorted(volumes, key=lambda volume: (volume.bbox[2][0], volume.bbox[0][0], volume.bbox[1][0]))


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
