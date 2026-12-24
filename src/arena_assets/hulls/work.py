"""Cut mesh files ahead of their use, a failed cut costs its own file its exact shape and nothing else."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from arena_assets.hulls.shapes import shaped
from arena_assets.hulls.store import Hulls, Shape, cache_dir, clean, fallback, find, key, missing, read, write
from arena_assets.utils.workers import DIED, feed, worker_count

logger = logging.getLogger(__name__)


def _stand_in(source: Path, shape: Shape, reason: str) -> None:
    """Let source collide as its single hull until a later cut succeeds."""
    hull = shaped(source, Shape.HULL)
    write(fallback(source, shape), key(source, shape), replace(hull, method=f"fallback {hull.method}, {reason}"))


def prepare(sources: Sequence[Path], shape: Shape = Shape.EXACT, report: Callable[[str], object] = logger.info, retry: bool = True, stopped: Callable[[], bool] = lambda: False) -> dict[Path, str]:
    """Cut the files of sources that have no pieces yet, the reason per file that has none afterwards. Without retry a file whose cut failed before keeps its stand-in. Once stopped holds, the rest stays uncut."""
    todo = sorted(missing(sources, shape, retry), key=lambda path: -path.stat().st_size)
    if not todo or stopped():
        return {}
    lost: dict[Path, str] = {}
    crashed: list[Path] = []

    def failed(job: str, reason: str) -> str:
        guarded, source = job.split("\t", 2)[1] == "1", Path(job.split("\t", 2)[2])
        if reason.startswith(DIED) and not guarded:
            crashed.append(source)
            return "crashed, cut again another way where it does"
        try:
            _stand_in(source, shape, reason)
        except Exception as exc:  # noqa: BLE001 - every reader raises its own kind on a broken file
            lost[source] = str(exc)
            return f"no collision shape: {exc}"
        return f"collides as one hull for now, cut again at the next start: {reason}"

    begin = time.monotonic()
    report(f"cutting the collision shapes of {len(todo)} mesh(es) on {worker_count(len(todo))} process(es), kept in {cache_dir()} for the next time")
    if not feed("arena_assets.hulls", [(f"{shape.value}\t0\t{source}", source.name) for source in todo], report, failed, stopped):
        return lost
    if crashed and not feed("arena_assets.hulls", [(f"{shape.value}\t1\t{source}", source.name) for source in crashed], report, failed, stopped):
        return lost
    clean()
    report(f"cut {len(todo) - len(lost)} of {len(todo)} in {time.monotonic() - begin:.0f} s")
    return lost


def pieces(source: Path, shape: Shape = Shape.EXACT) -> Hulls | None:
    """The stored pieces of source at shape or their stand-in, None before its cut."""
    path = find(source, shape) or fallback(source, shape)
    return read(path, key(source, shape))
