"""The pieces of a mesh file at a shape."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from arena_assets.hulls.store import Hulls, Shape
from arena_assets.utils.workers import Isolated

_FLAT_M = 0.002


def _box(points: np.ndarray) -> np.ndarray:
    """Corners of the box around points, every side at least 2 mm."""
    low, high = points.min(axis=0), points.max(axis=0)
    pad = np.maximum(_FLAT_M - (high - low), 0.0) / 2.0
    low, high = low - pad, high + pad
    return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])


@np.errstate(all="ignore")
def shaped(source: Path, shape: Shape, *, guarded: bool = False) -> Hulls:
    """The pieces of source at shape, the hull of its points when no part of it has a volume, ValueError for a file without triangles. Guarded, a part that crashes the cutter is cut in another way."""
    from arena_assets.hulls import cut as cutter

    meshes = cutter.load(source)
    points = np.concatenate([np.asarray(mesh.vertices) for mesh in meshes])
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 3:
        raise ValueError(f"{source} holds no triangle mesh")
    if shape is not Shape.HULL:
        if guarded:
            with Isolated(cutter.decompose_part, cutter.Crashed) as run:
                found = cutter.cut(meshes, decompose=shape is Shape.EXACT, run=run)
        else:
            found = cutter.cut(meshes, decompose=shape is Shape.EXACT)
        if found.pieces:
            method = "cut" if shape is Shape.EXACT else "parts"
            return Hulls(tuple(found.pieces), f"{method}, {found.crashed} part(s) cut another way after a crash" if found.crashed else method)
    if np.ptp(points, axis=0).min() < _FLAT_M:
        return Hulls((_box(points),), "box")
    side = float(np.ptp(points, axis=0).max())
    return Hulls((cutter.trimmed(points, 0.2 * cutter.error_limit(side)),), "hull")
