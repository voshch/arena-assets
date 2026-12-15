import importlib.util
import time

import numpy as np
import pytest
from test_seat_height import legs, mesh

from arena_assets.utils.affordance import capped_at_link, place_volumes

pytestmark = pytest.mark.skipif(importlib.util.find_spec("arena_simulation_setup") is None, reason="arena_simulation_setup comes with the Arena workspace")

ALL_SIDES = ("-x", "+x", "-y", "+y")
SHELF = ((-0.5, 0.5, -0.2, 0.2, 0.0, 0.05), (-0.5, 0.5, -0.2, 0.2, 0.40, 0.45), (-0.5, 0.5, -0.2, 0.2, 0.80, 0.85))
TABLE = ((-0.6, 0.6, -0.35, 0.35, 0.70, 0.75), *legs(-0.6, 0.6, -0.35, 0.35, 0.70))


def footprint(volume):
    return [bound for side in volume.bbox[:2] for bound in side]


def listed(volumes):
    return [volume.unstructure() for volume in volumes]


def test_two_boards_of_five_centimeters_give_two_closed_volumes_and_an_open_top():
    volumes = place_volumes(*mesh(*SHELF))
    assert [volume.bbox[2][0] for volume in volumes] == pytest.approx([0.05, 0.45, 0.85])
    assert [volume.bbox[2][1] for volume in volumes[:2]] == pytest.approx([0.40, 0.80])
    assert [volume.open_top for volume in volumes] == [False, False, True]
    for volume in volumes:
        assert footprint(volume) == pytest.approx([-0.5, 0.5, -0.2, 0.2])
        assert volume.access == ALL_SIDES


def test_flipped_winding_gives_the_same_volumes():
    assert listed(place_volumes(*mesh(*SHELF, flip=True))) == listed(place_volumes(*mesh(*SHELF)))


def test_a_table_gives_one_open_volume_on_its_top():
    volumes = place_volumes(*mesh(*TABLE))
    assert len(volumes) == 1
    assert volumes[0].open_top
    assert volumes[0].bbox[2][0] == pytest.approx(0.75)
    assert footprint(volumes[0]) == pytest.approx([-0.6, 0.6, -0.35, 0.35])
    assert volumes[0].access == ALL_SIDES


def test_a_slanted_top_gives_no_volume():
    points = np.array([[-0.5, -0.3, 0.4], [0.5, -0.3, 0.4], [-0.5, 0.3, 0.7], [0.5, 0.3, 0.7]])
    assert place_volumes(points, np.array([[0, 1, 2], [1, 3, 2]])) == []
    assert place_volumes(points, np.array([[0, 2, 1], [1, 2, 3]])) == []


def test_a_closed_box_with_an_inner_board_gives_only_its_top():
    box = (
        (-0.5, 0.5, -0.5, 0.5, 0.0, 0.05),
        (-0.5, 0.5, -0.5, 0.5, 0.50, 0.55),
        (-0.5, -0.44, -0.5, 0.5, 0.05, 0.50),
        (0.44, 0.5, -0.5, 0.5, 0.05, 0.50),
        (-0.44, 0.44, -0.5, -0.44, 0.05, 0.50),
        (-0.44, 0.44, 0.44, 0.5, 0.05, 0.50),
        (-0.44, 0.44, -0.44, 0.44, 0.25, 0.30),
    )
    volumes = place_volumes(*mesh(*box))
    assert len(volumes) == 1
    assert volumes[0].open_top
    assert volumes[0].bbox[2][0] == pytest.approx(0.55)


@pytest.mark.parametrize("flip", [False, True])
def test_an_item_baked_onto_a_board_splits_the_volume_of_the_board(flip):
    item = (-0.075, 0.075, -0.075, 0.075, 0.74, 0.84)
    volumes = place_volumes(*mesh((-0.5, 0.5, -0.3, 0.3, 0.70, 0.74), item, *legs(-0.5, 0.5, -0.3, 0.3, 0.70), flip=flip))
    assert len(volumes) >= 2
    for volume in volumes:
        assert volume.bbox[2][0] == pytest.approx(0.74)
        (x_min, x_max), (y_min, y_max), _ = volume.bbox
        assert x_max <= -0.075 or x_min >= 0.075 or y_max <= -0.075 or y_min >= 0.075
    assert sum((v.bbox[0][1] - v.bbox[0][0]) * (v.bbox[1][1] - v.bbox[1][0]) for v in volumes) > 0.45


def test_a_board_narrower_than_twenty_centimeters_gives_no_volume():
    assert place_volumes(*mesh((-0.5, 0.5, -0.09, 0.09, 0.40, 0.45), *legs(-0.5, 0.5, -0.09, 0.09, 0.40))) == []


def test_volumes_stay_inside_the_given_area():
    volumes = place_volumes(*mesh(*TABLE), ((0.0, 0.6), (-0.35, 0.35)))
    assert len(volumes) == 1
    assert footprint(volumes[0]) == pytest.approx([0.0, 0.6, -0.35, 0.35])
    assert place_volumes(*mesh(*TABLE), ((2.0, 3.0), (2.0, 3.0))) == []


def test_a_dense_mesh_is_analyzed_in_seconds():
    n = 316
    xs, ys = np.linspace(-0.6, 0.6, n + 1), np.linspace(-0.35, 0.35, n + 1)
    grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
    top = np.column_stack([grid, np.full(len(grid), 0.75)])
    index = np.arange((n + 1) * (n + 1)).reshape(n + 1, n + 1)
    a, b, c, d = index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel()
    triangles = np.concatenate([np.stack([a, b, c], axis=1), np.stack([b, d, c], axis=1)])
    legs_points, legs_triangles = mesh(*legs(-0.6, 0.6, -0.35, 0.35, 0.74))
    points = np.concatenate([top, legs_points])
    triangles = np.concatenate([triangles, legs_triangles + len(top)])
    assert len(triangles) > 199000
    started = time.perf_counter()
    volumes = place_volumes(points, triangles)
    assert time.perf_counter() - started < 60
    assert len(volumes) == 1
    assert volumes[0].bbox[2][0] == pytest.approx(0.75)


def test_a_link_volume_closes_at_the_wall_of_the_link_mesh():
    drawer = mesh((-0.2, 0.2, -0.18, 0.18, 0.10, 0.12), (-0.2, -0.18, -0.18, 0.18, 0.12, 0.24), (0.18, 0.2, -0.18, 0.18, 0.12, 0.24), (-0.18, 0.18, -0.18, -0.16, 0.12, 0.24), (-0.18, 0.18, 0.16, 0.18, 0.12, 0.24))
    (volume,) = place_volumes(*drawer, floor=0.0)
    assert volume.open_top
    capped = capped_at_link(volume, drawer[0])
    assert capped.bbox[2] == pytest.approx((0.12, 0.24))
    assert capped_at_link(capped, drawer[0]) is capped
