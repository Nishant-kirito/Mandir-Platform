import math

import pytest
from shapely.geometry import Point, box
from shapely.ops import unary_union

from app.design import compose, stamps


def _stamp(id_, kind, shape, quality="vector"):
    shape = stamps.normalise(shape, y_down=False)     # real stamps are unit height
    x0, y0, x1, y1 = shape.bounds
    return stamps.Stamp(id_, kind, id_, "t", "free", quality, (x1 - x0) / (y1 - y0), 0.2, 1.0, shape)


def _run():
    """A vine-like run, 4 : 1, three leaves on a stem."""
    return _stamp("run", "vine", unary_union([box(0, 0.45, 4, 0.55)] + [Point(1 + k, 0.5).buffer(0.3) for k in range(3)]))


def _wreath():
    ring = Point(0.5, 0.5).buffer(0.5).difference(Point(0.5, 0.5).buffer(0.3))
    return _stamp("wreath", "wreath", ring)


def test_band_gets_a_vine_run_tiled_inside_it_at_a_sane_size():
    st = _run()
    region = box(0, 0, 900, 150)
    kind, used, shapes, _ = compose.fill_zone(region, pool=[st])
    assert kind == "band" and used.id == "run"
    cover = unary_union(shapes)
    assert cover.within(region) and cover.bounds[2] - cover.bounds[0] > 0.8 * 900          # spans the band
    assert cover.bounds[3] - cover.bounds[1] <= compose.MAX_VINE_MM + 1e-6                    # never one giant flower on a big board


def test_vertical_strip_is_filled_lengthwise():
    _, _, shapes, _ = compose.fill_zone(box(0, 0, 60, 600), pool=[_run()])
    b = unary_union(shapes).bounds
    assert (b[3] - b[1]) > 5 * (b[2] - b[0])


def test_nothing_is_placed_that_the_cutter_cannot_cut_and_concepts_are_never_used():
    thin = _stamp("hair", "vine", box(0, 0.499, 4, 0.501))
    thin.min_width_ratio = 0.0005
    assert compose.fill_zone(box(0, 0, 400, 60), pool=[thin]) is None
    concept = _run()
    concept.quality = "concept"
    assert compose.fill_zone(box(0, 0, 400, 60), pool=[concept]) is None


def test_ring_is_sized_from_the_outer_radius_and_leaves_the_centre_open():
    centre = Point(0, 0)
    ring = compose.medallion_ring(centre, 100.0, pool=[_wreath()])
    st, shapes, opening = ring
    cover = unary_union(shapes)
    assert cover.bounds[2] - cover.bounds[0] == pytest.approx(200.0, rel=0.02)
    assert cover.distance(centre) >= opening - 1.0 and opening == pytest.approx(60.0, rel=0.05)
    assert compose.medallion_ring(centre, 100.0, pool=[_run()]) is None                        # a run is not a ring


def test_drawer_columns_from_detected_fronts():
    w = 790.0
    row = [(0.16 * w, 890, 0.38 * w, 1000), (0.39 * w, 905, 0.60 * w, 1000), (0.61 * w, 890, 0.83 * w, 1000)]
    ends = [(0.02 * w, 900, 0.13 * w, 1000), (0.86 * w, 900, 0.97 * w, 1000)]
    assert compose.drawer_columns(row + ends, w) == 3          # end blocks stand clear of the drawers
    assert compose.drawer_columns([(0.0, 840, w, 1000)], w) == 0   # one part spanning the whole cabinet says nothing
