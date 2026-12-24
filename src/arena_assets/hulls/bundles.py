"""The collision pieces of whole asset folders, written beside their meshes so that they ship with the models."""

from __future__ import annotations

import functools
import logging
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import yaml

from arena_assets.hulls.store import COLLIDER_SUFFIX, Shape, find, key, read, shipped, write
from arena_assets.hulls.work import prepare

logger = logging.getLogger(__name__)
_ANNOTATION = "annotation.yaml"
_SHIPPING = ContextVar("shipping", default=True)


def sdf_meshes(description: str, folder: Path, tag: str) -> list[tuple[str, Path]]:
    """(name, mesh file) of the visuals or collisions, by tag, of an SDF model lying in folder."""
    found = ((element.get("name", ""), element.findtext(".//mesh/uri")) for element in ET.fromstring(description).iter(tag))
    return [(name, folder / uri.removeprefix("file://")) for name, uri in found if uri]


def sdf_collision_files(description: str, folder: Path) -> list[Path]:
    """Mesh files an SDF model lying in folder collides with, what it is drawn with when it names none."""
    return list(dict.fromkeys(path for _, path in sdf_meshes(description, folder, "collision") or sdf_meshes(description, folder, "visual")))


def obj_collision_file(model: Path) -> Path:
    """Mesh file an OBJ model collides with, its own collider before itself."""
    collider = model.with_name(f"{model.stem}{COLLIDER_SUFFIX}")
    return collider if collider.is_file() else model


def collision_files(root: Path, report: Callable[[str], object] = logger.warning) -> dict[Path, Shape]:
    """Every mesh file a model below root collides with, and the shape its annotation asks for."""

    @functools.cache
    def shape_in(folder: Path) -> Shape:
        annotation = folder / _ANNOTATION
        if annotation.is_file():
            return Shape((yaml.safe_load(annotation.read_text()) or {}).get("collision", Shape.EXACT))
        return Shape.EXACT if folder in (root, folder.parent) else shape_in(folder.parent)

    found: dict[Path, Shape] = {}
    models = [*root.rglob("*.sdf"), *(path for path in root.rglob("*.obj") if path.stem == path.parent.name and not (path.parent / f"{path.stem}.sdf").exists())]
    for model in sorted(path for path in models if path.is_file()):
        try:
            files = sdf_collision_files(model.read_text(), model.parent) if model.suffix == ".sdf" else [obj_collision_file(model)]
            shape = shape_in(model.parent)
        except (ET.ParseError, OSError, ValueError, yaml.YAMLError) as exc:
            report(f"{model}: {exc}, its pieces are cut when it is used")
            continue
        found.update((path.resolve(), shape) for path in files if path.is_file())
    return found


@contextmanager
def shipping(enabled: bool) -> Iterator[None]:
    """Whether `ship` writes anything in this block, the builds an import runs included."""
    token = _SHIPPING.set(enabled)
    try:
        yield
    finally:
        _SHIPPING.reset(token)


def ship(roots: Iterable[Path], report: Callable[[str], object] = logger.info) -> list[Path]:
    """Write the pieces of every collision mesh below roots beside it, the files written. A mesh whose cut failed gets none."""
    if not _SHIPPING.get():
        return []
    files = {path: shape for root in roots for path, shape in collision_files(root, report).items()}
    for shape in Shape:
        prepare([path for path, wanted in files.items() if wanted is shape], shape, report)
    written = []
    for path, shape in files.items():
        digest, target = key(path, shape), shipped(path)
        if read(target, digest) is None and (kept := find(path, shape)) is not None and (pieces := read(kept, digest)) is not None:
            try:
                write(target, digest, pieces)
            except OSError as exc:
                report(f"{target} not written: {exc}")
                continue
            written.append(target)
    return written
