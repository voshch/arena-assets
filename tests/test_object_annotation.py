import importlib.util
import json
import math

import pytest

from arena_assets.impl import Face, converter
from arena_assets.impl.build.ObjectDatabaseBuilder import ObjectAnnotation
from arena_assets.utils.geom import BoundingBox


def make_annotation():
    return ObjectAnnotation(
        name="OfficeChair",
        path="objects/chair",
        desc="ergonomic office chair",
        tags=[
            "chair",
            "office",
            "hoi::sit",
            "material::plastic",
            "material::fabric",
            "color::black",
        ],
        face=Face.POS_X,
        note="wheels included",
        bounding_box=BoundingBox(((-0.5, 0.5), (-0.4, 0.4), (0.0, 1.2))),
    )


def test_metadata_roundtrip():
    annotation = make_annotation()
    restored = ObjectAnnotation.from_metadata(annotation.as_metadata)
    assert restored == annotation
    assert restored.as_metadata == annotation.as_metadata


@pytest.mark.skipif(importlib.util.find_spec("arena_simulation_setup") is not None, reason="affordances structure when arena_simulation_setup is installed")
def test_metadata_with_affordances_reads_without_arena_simulation_setup():
    metadata = {**make_annotation().as_metadata, "affordances": json.dumps({"sit": [{"bbox": [[0.0, 0.5], [0.0, 0.5]], "yaw": "-y"}]})}
    restored = ObjectAnnotation.from_metadata(metadata)
    assert restored.affordances == {}
    assert restored.name == "OfficeChair"


def test_metadata_extents():
    metadata = make_annotation().as_metadata
    assert metadata["width"] == 1.0
    assert metadata["depth"] == pytest.approx(0.8)
    assert metadata["height"] == 1.2
    assert metadata["volume"] == pytest.approx(0.96)


def test_parse_face():
    parse = ObjectAnnotation._parse_face
    assert parse(None) is Face.NEG_Y
    assert parse("") is Face.NEG_Y
    assert parse("+x") is Face.POS_X
    assert parse("garbage") is Face.NEG_Y


def test_parse_face_legacy_angles():
    for face in Face:
        assert ObjectAnnotation._parse_face(face.angle) is face
        assert ObjectAnnotation._parse_face(str(face.angle)) is face


def test_face_angle_is_back_azimuth():
    fronts = {
        Face.POS_X: (1.0, 0.0),
        Face.NEG_X: (-1.0, 0.0),
        Face.POS_Y: (0.0, 1.0),
        Face.NEG_Y: (0.0, -1.0),
        Face.XY: (math.sqrt(0.5), math.sqrt(0.5)),
    }
    for face, (x, y) in fronts.items():
        theta = math.radians(face.angle)
        assert math.isclose(-math.cos(theta), x, abs_tol=1e-9), face
        assert math.isclose(-math.sin(theta), y, abs_tol=1e-9), face


def test_as_text():
    text = make_annotation().as_text
    for part in (
        "Office Chair",
        "plastic",
        "black",
        "office",
        "ergonomic office chair",
        "wheels included",
    ):
        assert part in text


def test_structures_yaml_with_unknown_keys():
    """Unknown top-level keys must be ignored extra keys, not structuring errors."""
    data = {
        "name": "Armchair",
        "path": "Object/Armchair",
        "desc": "Armchair",
        "tags": ["office"],
        "color": ["black", "silver"],
        "material": ["leather", "metal"],
        "hoi": [],
        "face": "+x",
        "note": "",
        "bounding_box": [[-0.41, 0.41], [-0.52, 0.52], [0.0, 0.79]],
    }
    annotation = converter.structure(data, ObjectAnnotation)
    assert annotation.name == "Armchair"
    assert annotation.tags == ["office"]
    assert annotation.face is Face.POS_X
    assert annotation.asa == 0


def test_mass_round_trips_through_metadata_and_yaml_and_is_left_out_when_absent():
    import attrs

    loose = attrs.evolve(make_annotation(), mass=0.5)
    assert ObjectAnnotation.from_metadata(loose.as_metadata).mass == 0.5
    assert converter.unstructure(loose)["mass"] == 0.5
    assert "mass" not in converter.unstructure(make_annotation())
    assert ObjectAnnotation.from_metadata(make_annotation().as_metadata).mass is None


@pytest.mark.parametrize("mass", [0.0, -1.0])
def test_mass_that_is_no_positive_number_is_refused(mass):
    with pytest.raises(ValueError, match="mass"):
        ObjectAnnotation(name="Cube", path="objects/cube", mass=mass)
