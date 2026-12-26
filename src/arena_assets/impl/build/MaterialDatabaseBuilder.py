from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import attrs
import cattrs.gen

from arena_assets.impl import ANNOTATION_NAME, Annotation, AssetType, converter
from arena_assets.utils.logging import get_logger
from arena_assets.utils.texture import MAX_TEXTURE_PX, limit_images

from . import DatabaseBuilder, OptionRegistry

logger = get_logger("build.material")


@attrs.define
class MaterialAnnotation(Annotation):
    """A material and the look simulators without MDL give it: pictures by their path inside it, `color` alone or as the factor on the picture, `texture_size` in meters."""

    texture: str | None = None
    normal_texture: str | None = None
    color: str | None = attrs.field(default=None, validator=attrs.validators.optional(attrs.validators.matches_re(r"#[0-9A-Fa-f]{6}")))
    texture_size: tuple[float, float] | None = attrs.field(default=None, validator=attrs.validators.optional(attrs.validators.deep_iterable(attrs.validators.gt(0))))


_LOOK_KEYS = ("texture", "normal_texture", "color", "texture_size")
converter.register_unstructure_hook(MaterialAnnotation, cattrs.gen.make_dict_unstructure_fn(MaterialAnnotation, converter, **{key: cattrs.gen.override(omit_if_default=True) for key in _LOOK_KEYS}))


class MaterialDatabaseBuilder(DatabaseBuilder[MaterialAnnotation]):
    _annotation_cls = MaterialAnnotation
    _DISCOVER_PATH = "Material"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        def store_db(annotation: MaterialAnnotation) -> None:
            self._db.store(AssetType.MATERIAL.value, annotation)

        self._pipeline.append(store_db)
        self._max_texture = MAX_TEXTURE_PX

    @classmethod
    def read_annotation_file(cls, dir_path: Path) -> MaterialAnnotation | Exception:
        annotation = super().read_annotation_file(dir_path)
        if isinstance(annotation, Exception):
            return annotation
        for key, picture in (("texture", annotation.texture), ("normal_texture", annotation.normal_texture)):
            if picture is not None and not ((dir_path / picture).is_file() and (dir_path / picture).resolve().is_relative_to(dir_path.resolve())):
                return ValueError(f"{key} {picture!r} is no file of the material {dir_path.name}")
        return annotation

    def process_entity(self, annotation, dest):
        try:
            shutil.copytree(
                annotation.path,
                dest,
                ignore=shutil.ignore_patterns(ANNOTATION_NAME),
                dirs_exist_ok=True,
            )
            if self._max_texture > 0:
                for path, (size, new_size) in limit_images(Path(dest), self._max_texture).items():
                    logger.info("Texture %s of %s: %dx%d to %dx%d", path.name, annotation.path, *size, *new_size)

            return annotation

        except Exception as e:
            logger.error(
                "Unexpected error processing entity %s: %s", annotation.path, e
            )
            return None

    enable = OptionRegistry()

    @enable.register("max-texture")
    def max_texture(self, pixels: str = str(MAX_TEXTURE_PX)):
        self._max_texture = int(pixels)
        logger.info("Fitting textures into %d px, 0 keeps them as they are.", self._max_texture)

    @enable.register("procthor")
    def procthor(self):
        logger.info("Enabling Procthor export option.")
        self._procthor = {}
        self._pipeline.append(
            lambda annotation: self._procthor.update(
                {annotation.path.replace(os.sep, "_"): {"todo": None}}
            )
        )

        def export():
            with open(self.output_path / "arena-materials-database.json", "w") as f:
                json.dump(self._procthor, f, indent=4)

        self._post.append(export)
