import importlib.util
import math
import time

import numpy as np
import pytest
import shapely
from test_seat_height import legs, mesh

from arena_assets.utils.affordance import Triangles, capped_at_link, place_volumes, prism_violations

pytestmark = pytest.mark.skipif(importlib.util.find_spec("arena_simulation_setup") is None, reason="arena_simulation_setup comes with the Arena workspace")

ALL_SIDES = ("-x", "+x", "-y", "+y")
SHELF = ((-0.5, 0.5, -0.2, 0.2, 0.0, 0.05), (-0.5, 0.5, -0.2, 0.2, 0.40, 0.45), (-0.5, 0.5, -0.2, 0.2, 0.80, 0.85))
TABLE = ((-0.6, 0.6, -0.35, 0.35, 0.70, 0.75), *legs(-0.6, 0.6, -0.35, 0.35, 0.70))


def place(points, triangles, *args, **kwargs):
    volumes = place_volumes(points, triangles, *args, **kwargs)
    for volume in volumes:
        assert prism_violations(Triangles.of(points, triangles), volume) == 0
    return volumes


def merged(*meshes):
    offsets = np.cumsum([0, *(len(points) for points, _ in meshes)])
    return np.concatenate([points for points, _ in meshes]), np.concatenate([triangles + offset for (_, triangles), offset in zip(meshes, offsets, strict=False)])


def footprint(volume):
    return [bound for side in volume.bbox[:2] for bound in side]


def listed(volumes):
    return [volume.unstructure() for volume in volumes]


def test_two_boards_of_five_centimeters_give_two_closed_volumes_and_an_open_top():
    volumes = place(*mesh(*SHELF))
    assert [volume.bbox[2][0] for volume in volumes] == pytest.approx([0.05, 0.45, 0.85])
    assert [volume.bbox[2][1] for volume in volumes[:2]] == pytest.approx([0.40, 0.80])
    assert [volume.open_top for volume in volumes] == [False, False, True]
    for volume in volumes:
        assert footprint(volume) == pytest.approx([-0.5, 0.5, -0.2, 0.2], abs=0.01)
        assert volume.access == ALL_SIDES


def test_flipped_winding_gives_the_same_volumes():
    assert listed(place(*mesh(*SHELF, flip=True))) == listed(place(*mesh(*SHELF)))


def test_a_table_gives_one_open_volume_on_its_top():
    volumes = place(*mesh(*TABLE))
    assert len(volumes) == 1
    assert volumes[0].open_top
    assert volumes[0].bbox[2][0] == pytest.approx(0.75)
    assert footprint(volumes[0]) == pytest.approx([-0.6, 0.6, -0.35, 0.35], abs=0.01)
    assert volumes[0].access == ALL_SIDES


def test_a_slanted_top_gives_no_volume():
    points = np.array([[-0.5, -0.3, 0.4], [0.5, -0.3, 0.4], [-0.5, 0.3, 0.7], [0.5, 0.3, 0.7]])
    assert place(points, np.array([[0, 1, 2], [1, 3, 2]])) == []
    assert place(points, np.array([[0, 2, 1], [1, 2, 3]])) == []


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
    volumes = place(*mesh(*box))
    assert len(volumes) == 1
    assert volumes[0].open_top
    assert volumes[0].bbox[2][0] == pytest.approx(0.55)


@pytest.mark.parametrize("flip", [False, True])
def test_an_item_baked_onto_a_board_leaves_a_hole_in_the_volume_of_the_board(flip):
    item = (-0.075, 0.075, -0.075, 0.075, 0.74, 0.84)
    volumes = place(*mesh((-0.5, 0.5, -0.3, 0.3, 0.70, 0.74), item, *legs(-0.5, 0.5, -0.3, 0.3, 0.70), flip=flip))
    assert len(volumes) == 1
    (volume,) = volumes
    assert volume.bbox[2][0] == pytest.approx(0.74)
    assert len(volume.footprint.interiors) == 1
    assert not volume.footprint.intersects(shapely.box(-0.075, -0.075, 0.075, 0.075).buffer(-0.001))
    assert volume.footprint.area > 0.45


def test_a_board_narrower_than_ten_centimeters_gives_no_volume():
    assert place(*mesh((-0.5, 0.5, -0.045, 0.045, 0.40, 0.45), *legs(-0.5, 0.5, -0.045, 0.045, 0.40))) == []


def test_volumes_stay_inside_the_given_area():
    volumes = place(*mesh(*TABLE), ((0.0, 0.6), (-0.35, 0.35)))
    assert len(volumes) == 1
    assert footprint(volumes[0]) == pytest.approx([0.0, 0.6, -0.35, 0.35], abs=0.01)
    assert place(*mesh(*TABLE), ((2.0, 3.0), (2.0, 3.0))) == []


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
    volumes = place(points, triangles)
    assert time.perf_counter() - started < 60
    assert len(volumes) == 1
    assert volumes[0].bbox[2][0] == pytest.approx(0.75)


def test_a_link_volume_closes_at_the_wall_of_the_link_mesh():
    drawer = mesh((-0.2, 0.2, -0.18, 0.18, 0.10, 0.12), (-0.2, -0.18, -0.18, 0.18, 0.12, 0.24), (0.18, 0.2, -0.18, 0.18, 0.12, 0.24), (-0.18, 0.18, -0.18, -0.16, 0.12, 0.24), (-0.18, 0.18, 0.16, 0.18, 0.12, 0.24))
    (volume,) = place(*drawer, floor=0.0)
    assert volume.open_top
    capped = capped_at_link(volume, drawer[0])
    assert capped.bbox[2] == pytest.approx((0.12, 0.24))
    assert capped_at_link(capped, drawer[0]) is capped


def overlaps(volume, x, y):
    return volume.footprint.intersection(shapely.box(x[0], y[0], x[1], y[1])).area > 1e-6


def test_side_panels_rising_above_the_board_stay_out_of_the_volume():
    panels = ((-0.5, -0.46, -0.2, 0.2, 0.45, 1.0), (0.46, 0.5, -0.2, 0.2, 0.45, 1.0))
    volumes = place(*mesh((-0.5, 0.5, -0.2, 0.2, 0.40, 0.45), *panels))
    assert volumes
    for volume in volumes:
        assert volume.bbox[2][0] == pytest.approx(0.45)
        assert not any(overlaps(volume, (panel[0], panel[1]), (panel[2], panel[3])) for panel in panels)
    assert max(volume.bbox[0][1] - volume.bbox[0][0] for volume in volumes) > 0.8


def test_a_shelf_with_uncapped_side_panels_keeps_every_volume_clear_of_them():
    boards = ((-0.5, 0.5, -0.2, 0.2, 0.0, 0.05), (-0.5, 0.5, -0.2, 0.2, 0.40, 0.45))
    panels = ((-0.5, -0.46, -0.2, 0.2, 0.05, 0.9), (0.46, 0.5, -0.2, 0.2, 0.05, 0.9))
    volumes = place(*mesh(*boards, *panels))
    assert [volume.open_top for volume in volumes] == [False, True]
    assert volumes[0].bbox[2] == pytest.approx((0.05, 0.40))
    assert volumes[1].bbox[2][0] == pytest.approx(0.45)
    for volume in volumes:
        assert volume.bbox[0][0] >= -0.46 - 1e-9
        assert volume.bbox[0][1] <= 0.46 + 1e-9


def test_a_slanted_panel_crossing_a_top_keeps_the_open_volume_beside_it():
    board = mesh((-0.5, 0.5, -0.3, 0.3, 0.70, 0.74), *legs(-0.5, 0.5, -0.3, 0.3, 0.70))
    panel = (np.array([[-0.3, -0.3, 0.5], [0.3, -0.3, 1.1], [-0.3, 0.3, 0.5], [0.3, 0.3, 1.1]]), np.array([[0, 1, 2], [1, 3, 2]]))
    volumes = place(*merged(board, panel))
    assert volumes
    for volume in volumes:
        if volume.open_top:
            assert not overlaps(volume, (-0.05, 0.3), (-0.3, 0.3))
    assert any(volume.open_top for volume in volumes)


def test_an_l_shaped_table_with_a_higher_top_over_one_corner_gives_no_open_volume_under_it():
    low = (-0.6, 0.6, -0.35, 0.35, 0.70, 0.74)
    high = (0.3, 0.6, 0.0, 0.35, 1.10, 1.14)
    volumes = place(*mesh(low, high, *legs(-0.6, 0.6, -0.35, 0.35, 0.70)))
    open_volumes = [volume for volume in volumes if volume.open_top and volume.bbox[2][0] == pytest.approx(0.74)]
    assert open_volumes
    assert not any(overlaps(volume, (0.3, 0.6), (0.0, 0.35)) for volume in open_volumes)
    closed = [volume for volume in volumes if not volume.open_top and volume.bbox[2][0] == pytest.approx(0.74)]
    assert closed
    assert all(volume.bbox[2][1] == pytest.approx(1.10) for volume in closed)
    assert sum((v.bbox[0][1] - v.bbox[0][0]) * (v.bbox[1][1] - v.bbox[1][0]) for v in volumes if v.bbox[2][0] == pytest.approx(0.74)) > 0.8


def test_a_slatted_deck_with_four_centimeter_gaps_is_one_volume():
    slats = [(-0.6, 0.6, -0.5 + 0.2 * k, -0.34 + 0.2 * k, 0.15, 0.18) for k in range(5)]
    volumes = place(*mesh(*slats), floor=0.0)
    assert len(volumes) == 1
    assert volumes[0].open_top
    assert volumes[0].bbox[2][0] == pytest.approx(0.18)
    assert volumes[0].bbox[1][1] - volumes[0].bbox[1][0] > 0.9


def test_a_gap_with_a_rod_across_it_is_not_bridged():
    slats = [(-0.6, 0.6, -0.5 + 0.2 * k, -0.34 + 0.2 * k, 0.15, 0.18) for k in range(2)]
    rod = (-0.6, 0.6, -0.34, -0.30, 0.15, 0.30)
    volumes = place(*mesh(*slats, rod), floor=0.0)
    assert volumes
    assert not any(volume.footprint.contains(shapely.Point(0.0, -0.32)) for volume in volumes)


def test_a_convex_polygon_area_limits_the_volumes_to_cells_inside_it():
    polygon = ((-0.6, -0.35), (0.6, -0.35), (0.6, 0.0), (0.0, 0.35), (-0.6, 0.35))
    volumes = place(*mesh(*TABLE), polygon)
    assert volumes
    for volume in volumes:
        assert shapely.Polygon(polygon).buffer(1e-6).contains(volume.footprint)
    square = ((0.0, -0.35), (0.6, -0.35), (0.6, 0.35), (0.0, 0.35))
    assert listed(place(*mesh(*TABLE), square)) == listed(place(*mesh(*TABLE), ((0.0, 0.6), (-0.35, 0.35))))


def test_prism_violations_counts_the_triangles_poking_into_a_box():
    from arena_simulation_setup.utils.affordance import Volume

    box = Volume(bbox=((-0.1, 0.1), (-0.1, 0.1), (0.0, 0.5)))
    poke = np.array([[0.0, 0.0, 0.25], [0.5, 0.0, 0.25], [0.0, 0.5, 0.25]])
    outside = poke + np.array([2.0, 0.0, 0.0])
    resting = np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]])
    wall = np.array([[0.1, -0.5, 0.0], [0.1, 0.5, 0.0], [0.1, 0.0, 0.5]])
    points = np.concatenate([poke, outside, resting, wall])
    triangles = np.arange(12).reshape(4, 3)
    assert prism_violations(Triangles.of(points, triangles), box) == 1
    assert prism_violations(Triangles.of(points, triangles[:1]), box) == 1
    assert prism_violations(Triangles.of(points, triangles[1:]), box) == 0


def test_prism_violations_count_a_vertical_wall_through_the_box_whose_clipped_corners_are_almost_collinear():
    from arena_simulation_setup.utils.affordance import Volume

    box = Volume(bbox=((-0.442, 0.442), (-0.196, 0.142), (0.05, 0.75)))
    wall = np.array([[-0.45, -0.17, 0.05], [-0.45, -0.17, 0.75], [0.45, -0.17, 0.05], [0.45, -0.17, 0.75]])
    assert prism_violations(Triangles.of(wall, np.array([[0, 1, 2], [2, 1, 3]])), box) == 2


def test_prism_violations_of_an_open_top_volume_reach_to_infinity():
    from arena_simulation_setup.utils.affordance import Volume

    volume = Volume(bbox=((-0.1, 0.1), (-0.1, 0.1), (0.0, float("inf"))))
    roof = np.array([[-1.0, -1.0, 9.0], [1.0, -1.0, 9.0], [0.0, 1.0, 9.0]])
    assert prism_violations(Triangles.of(roof, np.array([[0, 1, 2]])), volume) == 1
    assert prism_violations(Triangles.of(roof, np.array([[0, 1, 2]])), Volume(bbox=((-0.1, 0.1), (-0.1, 0.1), (0.0, 1.0)))) == 0


def disc(radius, z0, z1, center=(0.0, 0.0), sides=96, inner=0.0, start=0.0, sweep=2 * np.pi):
    angles = np.linspace(start, start + sweep, sides + 1) if sweep < 2 * np.pi else np.linspace(0, 2 * np.pi, sides, endpoint=False)
    rim = np.column_stack([center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles)])
    if inner:
        core = np.column_stack([center[0] + inner * np.cos(angles), center[1] + inner * np.sin(angles)])
    else:
        core = np.array([center])
    n, m = len(rim), len(core)
    ring = np.concatenate([core, rim])
    points = np.concatenate([np.column_stack([ring, np.full(len(ring), z)]) for z in (z0, z1)])
    count = len(ring)
    triangles = []
    for z_offset, flip in ((count, False), (0, True)):
        faces = []
        if inner:
            for k in range(n - (0 if sweep >= 2 * np.pi else 1)):
                k2 = (k + 1) % n
                faces += [(k, m + k, m + k2), (k, m + k2, k2)] if m == n else []
        else:
            faces = [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)]
        triangles += [tuple(v + z_offset for v in (f[::-1] if flip else f)) for f in faces]
    return points, np.array(triangles)


def test_a_round_top_becomes_one_cylinder_inside_its_free_cells():
    top = disc(0.5, 0.70, 0.74)
    volumes = place(*merged(top, mesh(*legs(-0.4, 0.4, -0.4, 0.4, 0.70))))
    assert len(volumes) == 1
    (volume,) = volumes
    assert volume.circle is not None
    x, y, r = volume.circle
    assert (x, y) == pytest.approx((0.0, 0.0), abs=0.02)
    assert 0.46 <= r <= 0.5
    assert volume.open_top
    assert volume.bbox[2][0] == pytest.approx(0.74)
    assert volume.unstructure()["circle"] == {"center": [x, y], "r": r}


def cell_coverage(volumes, free):
    xs = np.arange(-1.5 + 0.01, 1.5, 0.02)
    grid_x, grid_y = np.meshgrid(xs, xs, indexing="ij")
    wanted = free(grid_x, grid_y)
    covered = np.zeros_like(wanted)
    for volume in volumes:
        covered |= shapely.contains_xy(volume.footprint, grid_x, grid_y)
    return (covered & wanted).sum() / wanted.sum()


def test_a_curved_ledge_becomes_one_polygon_covering_most_of_it():
    ledge = disc(0.9, 0.70, 0.74, inner=0.6, start=0.0, sweep=np.pi / 2, sides=48)
    volumes = place(*ledge, floor=0.0)
    assert len(volumes) == 1
    assert volumes[0].open_top
    assert volumes[0].bbox[2][0] == pytest.approx(0.74)
    assert cell_coverage(volumes, lambda x, y: (x * x + y * y >= 0.6**2) & (x * x + y * y <= 0.9**2) & (x >= 0) & (y >= 0)) >= 0.9


def test_an_l_shaped_top_becomes_one_volume():
    boards = ((-0.6, 0.6, -0.3, 0.0, 0.70, 0.74), (-0.6, 0.0, 0.0, 0.5, 0.70, 0.74))
    volumes = place(*mesh(*boards), floor=0.0)
    assert len(volumes) == 1
    assert volumes[0].footprint.area >= 0.95 * (1.2 * 0.3 + 0.6 * 0.5)
    assert len(volumes[0].footprint.exterior.coords) - 1 == 6


def test_a_top_with_a_hole_keeps_the_hole():
    boards = (
        (-0.5, 0.5, -0.5, -0.2, 0.70, 0.74),
        (-0.5, 0.5, 0.2, 0.5, 0.70, 0.74),
        (-0.5, -0.2, -0.2, 0.2, 0.70, 0.74),
        (0.2, 0.5, -0.2, 0.2, 0.70, 0.74),
    )
    post = (-0.05, 0.05, -0.05, 0.05, 0.30, 1.0)
    volumes = place(*mesh(*boards, post), floor=0.0)
    assert len(volumes) == 1
    assert len(volumes[0].footprint.interiors) == 1


def test_a_slab_with_a_curved_edge_gets_a_smooth_outline_on_the_arc():
    slab = disc(0.6, 0.70, 0.74, sweep=np.pi, sides=48)
    volumes = place(*slab, floor=0.0)
    assert volumes
    corners = [corner for volume in volumes for corner in volume.corners]
    on_arc = [corner for corner in corners if corner[1] > 0.02]
    assert len(on_arc) >= 6
    assert all(abs(math.hypot(*corner) - 0.596) <= 0.005 for corner in on_arc)
    assert sum(abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(v.corners, [*v.corners[1:], v.corners[0]], strict=True))) / 2 for v in volumes) >= 0.95 * np.pi * 0.6**2 / 2


def test_a_slab_under_an_overhanging_slab_splits_into_an_open_and_a_covered_part():
    low = (-0.5, 0.5, -0.3, 0.3, 0.70, 0.74)
    high = (0.1, 0.7, -0.5, 0.5, 1.10, 1.14)
    volumes = place(*mesh(low, high), floor=0.0)
    under = [volume for volume in volumes if volume.bbox[2][0] == pytest.approx(0.74)]
    open_parts = [volume for volume in under if volume.open_top]
    covered = [volume for volume in under if not volume.open_top]
    assert open_parts
    assert covered
    assert all(volume.bbox[2][1] == pytest.approx(1.10) for volume in covered)
    assert not any(overlaps(volume, (0.1, 0.7), (-0.5, 0.5)) for volume in open_parts)
    assert sum((v.bbox[0][1] - v.bbox[0][0]) * (v.bbox[1][1] - v.bbox[1][0]) for v in under) >= 0.9 * 0.6


def test_an_enclosed_bottom_panel_below_three_centimeters_gets_a_volume_but_a_bare_plinth_does_not():
    cabinet = (
        (-0.4, 0.4, -0.3, 0.3, 0.0, 0.02),
        (-0.4, 0.4, -0.3, 0.3, 0.50, 0.54),
        (-0.4, -0.37, -0.3, 0.3, 0.02, 0.50),
        (0.37, 0.4, -0.3, 0.3, 0.02, 0.50),
        (-0.37, 0.37, 0.27, 0.3, 0.02, 0.50),
    )
    volumes = place(*mesh(*cabinet), floor=0.0)
    bottom = [volume for volume in volumes if volume.bbox[2][0] == pytest.approx(0.02)]
    assert len(bottom) == 1
    assert bottom[0].bbox[2][1] == pytest.approx(0.50)
    assert place(*mesh((-0.4, 0.4, -0.3, 0.3, 0.0, 0.02)), floor=0.0) == []


def test_an_l_slab_volume_stays_inside_the_slab_and_leaves_the_notch_corner_empty():
    boards = ((-0.6, 0.6, -0.3, 0.0, 0.70, 0.74), (-0.6, 0.0, 0.0, 0.5, 0.70, 0.74))
    outline = shapely.Polygon([(-0.6, -0.3), (0.6, -0.3), (0.6, 0.0), (0.0, 0.0), (0.0, 0.5), (-0.6, 0.5)])
    (volume,) = place(*mesh(*boards), floor=0.0)
    assert outline.buffer(1e-6).contains(volume.footprint)
    assert not volume.footprint.contains(shapely.Point(0.02, 0.02))


def test_a_closed_gap_between_two_slabs_does_not_fill_the_notch_of_the_l_slab():
    boards = ((-0.6, 0.6, -0.3, 0.0, 0.70, 0.74), (-0.6, 0.0, 0.0, 0.5, 0.70, 0.74), (0.3, 0.6, 0.04, 0.5, 0.70, 0.74))
    volumes = place(*mesh(*boards), floor=0.0)
    assert volumes
    notch = shapely.Point(0.02, 0.02)
    assert not any(volume.footprint.contains(notch) for volume in volumes)
    assert any(volume.footprint.contains(shapely.Point(0.45, 0.2)) for volume in volumes)
