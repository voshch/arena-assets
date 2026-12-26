"""Collision pieces on disk: beside the mesh when they ship with a model, else in a cache shared by every process that uses the data directory."""

from __future__ import annotations

import fcntl
import functools
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from arena_assets.utils.mesh_io import collada_meter

VERSION = 6
FORMAT = f"# arena-hulls/{VERSION}"
SUFFIX = ".hulls.obj"
COLLIDER_SUFFIX = ".collider.obj"
_STALE_S = 30 * 86400.0
_ENTRY = re.compile(r"^[0-9a-f]{64}(\.fallback)?\.obj$")

logger = logging.getLogger(__name__)


class Shape(StrEnum):
    """How closely the pieces follow the mesh."""

    EXACT = "exact"
    SIMPLE = "simple"
    HULL = "hull"


@dataclass(frozen=True)
class Hulls:
    """Convex pieces of one mesh as corner points in its frame, and the way they were made."""

    pieces: tuple[np.ndarray, ...]
    method: str


def cache_dir(name: str = "hulls") -> Path:
    """Where what is made from assets is kept: under $ARENA_DATA_DIR, in the temporary directory without one."""
    data = os.environ.get("ARENA_DATA_DIR")
    return (Path(data) / "cache" if data else Path(tempfile.gettempdir()) / "arena_cache") / name


def _geometry_files(source: Path) -> list[Path]:
    """source and the files its geometry lies in."""
    if source.suffix.lower() != ".gltf":
        return [source]
    uris = (buffer.get("uri", "") for buffer in json.loads(source.read_text()).get("buffers", ()))
    return [source, *(source.parent / unquote(uri) for uri in uris if uri and not uri.startswith("data:"))]


@functools.lru_cache(maxsize=4096)
def _digest(files: tuple[tuple[str, int, int], ...]) -> str:
    digest = hashlib.sha256()
    for path, _, _ in files:
        with open(path, "rb") as fh:
            digest.update(hashlib.file_digest(fh, "sha256").digest())
    return digest.hexdigest()


def content_digest(files: Sequence[Path]) -> str:
    """Digest of the bytes of files in their order, read again only when a file changed."""
    return _digest(tuple((str(path), stat.st_mtime_ns, stat.st_size) for path in files for stat in (path.stat(),)))


def key(source: Path, shape: Shape = Shape.EXACT) -> str:
    """Digest of the geometry of source, the cutter's version and shape, and a collada unit other than meters, the same for equal files wherever they lie."""
    meter = collada_meter(source)
    unit = "" if meter == 1.0 else f"|{meter}"
    return hashlib.sha256(f"{content_digest(_geometry_files(source))}|{VERSION}|{shape.value}|{source.suffix.lower()}{unit}".encode()).hexdigest()


def write(path: Path, digest: str, hulls: Hulls) -> None:
    """Write hulls to path in one step, as an OBJ with one object per piece."""
    from scipy.spatial import ConvexHull, QhullError

    lines, base = [FORMAT, f"# key {digest}", f"# method {hulls.method}"], 1
    for index, points in enumerate(hulls.pieces):
        try:
            hull = ConvexHull(points)
        except QhullError:
            hull = ConvexHull(points, qhull_options="QJ")
        order = {int(corner): place for place, corner in enumerate(hull.vertices)}
        center = hull.points[hull.vertices].mean(axis=0)
        lines.append(f"o piece_{index}")
        lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in hull.points[hull.vertices]]
        for corners in hull.simplices:
            a, b, c = hull.points[corners]
            first, second, third = (order[int(corner)] + base for corner in corners)
            lines.append(f"f {first} {second} {third}" if np.dot(np.cross(b - a, c - a), a - center) >= 0.0 else f"f {first} {third} {second}")
        base += len(order)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, stage = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w") as fh:
            fh.write("\n".join([*lines, "# end", ""]))
        os.chmod(stage, 0o644)
        os.replace(stage, path)
    except BaseException:
        Path(stage).unlink(missing_ok=True)
        raise


def read(path: Path, digest: str | None = None) -> Hulls | None:
    """The pieces in path, None when it is missing, incomplete, of another version or not made for digest."""
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    if len(lines) < 4 or lines[0] != FORMAT or lines[-1] != "# end" or (digest is not None and lines[1] != f"# key {digest}"):
        return None
    pieces: list[list[tuple[float, float, float]]] = []
    for line in lines[3:]:
        if line.startswith("o "):
            pieces.append([])
        elif line.startswith("v "):
            x, y, z = line.split()[1:4]
            pieces[-1].append((float(x), float(y), float(z)))
    return Hulls(tuple(np.asarray(points) for points in pieces), lines[2].removeprefix("# method "))


def shipped(source: Path) -> Path:
    """Where the pieces lie that ship with source."""
    return source.with_name(source.name + SUFFIX)


def find(source: Path, shape: Shape = Shape.EXACT) -> Path | None:
    """File of the pieces of source at shape, None when they still have to be cut."""
    digest = key(source, shape)
    beside = shipped(source)
    if beside.is_file() and read(beside, digest) is not None:
        return beside
    cached = cache_dir() / f"{digest}.obj"
    if read(cached, digest) is None:
        return None
    with _ignoring_disk():
        os.utime(cached)
    return cached


def fallback(source: Path, shape: Shape = Shape.EXACT) -> Path:
    """Where the stand-in lies that source collides as after its cut was aborted, until a later cut succeeds."""
    return cache_dir() / f"{key(source, shape)}.fallback.obj"


@contextmanager
def _ignoring_disk() -> Iterator[None]:
    try:
        yield
    except OSError as exc:
        logger.debug("hull cache: %s", exc)


@contextmanager
def _claimed(path: Path) -> Iterator[None]:
    """Hold path for one process at a time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            path.unlink(missing_ok=True)


def store(source: Path, shape: Shape, target: Path | None = None, *, guarded: bool = False) -> Path:
    """Cut source and keep the pieces at target, by default in the cache, unless another process did meanwhile. Guarded, a part that crashes the cutter is cut in another way."""
    from arena_assets.hulls.shapes import shaped

    digest = key(source, shape)
    path = target or cache_dir() / f"{digest}.obj"
    with _claimed(path.with_name(f".{path.name}.lock")):
        if read(path, digest) is None:
            write(path, digest, shaped(source, shape, guarded=guarded))
            fallback(source, shape).unlink(missing_ok=True)
    return path


def clean(now: float | None = None) -> int:
    """Delete cached pieces nobody read for 30 days, the count of them."""
    limit = (time.time() if now is None else now) - _STALE_S
    gone = 0
    for path in cache_dir().glob("*.obj") if cache_dir().is_dir() else ():
        with _ignoring_disk():
            if _ENTRY.match(path.name) and path.stat().st_mtime < limit:
                path.unlink()
                gone += 1
    return gone


def missing(sources: Sequence[Path], shape: Shape = Shape.EXACT, retry: bool = True) -> list[Path]:
    """The files of sources without pieces yet, one of each content. Without retry a stand-in counts as pieces."""
    seen: dict[str, Path] = {}
    for source in sources:
        if find(source, shape) is None and (retry or read(fallback(source, shape), key(source, shape)) is None):
            seen.setdefault(key(source, shape), source)
    return list(seen.values())
