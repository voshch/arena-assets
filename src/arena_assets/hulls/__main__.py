"""The cutting process `prepare` feeds with 'shape<TAB>guarded<TAB>path' lines, guarded being 1 after a crash."""

from pathlib import Path

from arena_assets.hulls.store import Shape, store
from arena_assets.utils.workers import serve


def _cut(job: str) -> None:
    shape, guarded, path = job.split("\t", 2)
    store(Path(path), Shape(shape), guarded=guarded == "1")


if __name__ == "__main__":
    serve(_cut)
