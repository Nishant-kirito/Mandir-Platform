"""The design library: placement, matching and a user-chosen back panel."""
import json

import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon, box

from app.design import library
from app.design.build_model import cut_pieces
from app.design.hybrid import traced_design
from app.design.template import build_design
from app.schemas import DesignParams, Motif, PanelDesign, Pattern, PartLabel
from tests.test_hybrid import PARAMS, _detection


def _panel(aspect=0.5):
    """Material with a round cut-out in the middle and four small ones at the corners (unit height, y up)."""
    mat = box(0, 0, aspect, 1)
    cuts = [Point(aspect / 2, 0.5).buffer(0.2)] + [Point(x, y).buffer(0.05) for x in (0.12, aspect - 0.12) for y in (0.12, 0.88)]
    return library.Entry("t:1", "back_panel", "t", "vector", aspect, False, mat.difference(*cuts) if False else mat.difference(cuts[0].union(cuts[1]).union(cuts[2]).union(cuts[3]).union(cuts[4])))


def _install(tmp_path, monkeypatch, entries):
    rows = [dict(id=e.id, role=e.role, source=e.source, quality=e.quality, aspect=e.aspect, deity=e.deity, wkt=e.material.wkt) for e in entries]
    (tmp_path / "index.json").write_text(json.dumps(rows))
    monkeypatch.setenv("MANDIR_LIBRARY_DIR", str(tmp_path))
    library.load.cache_clear()


def test_place_stretches_close_aspects_and_keeps_proportions_otherwise():
    entry = _panel(0.5)
    close = library.place(entry, (0, 0, 520, 1000))        # aspect 0.52 vs 0.5: stretched to fill
    xs = [b for p in close for b in p.bounds[::2]]
    assert min(xs) < 80 and max(xs) > 440
    far = library.place(entry, (0, 0, 1000, 1000))         # aspect 1.0 vs 0.5: uniform scale, centred, never squashed
    centre = max(far, key=lambda q: q.area)
    x0, y0, x1, y1 = centre.bounds
    assert abs((x1 - x0) - (y1 - y0)) < 1.0                # the round cut-out stays round
    assert abs((x0 + x1) / 2 - 500) < 1.0
    assert min(p.bounds[0] for p in far) > 200             # clear border either side


def test_match_prefers_the_same_design_and_refuses_unrelated_ones(tmp_path, monkeypatch):
    target = _panel(0.5)
    other = library.Entry("t:2", "back_panel", "t", "vector", 0.5, False, box(0, 0, 0.5, 1).difference(box(0.05, 0.05, 0.45, 0.12)))
    deity = library.Entry("t:3", "back_panel", "t", "vector", 0.5, True, target.material)
    _install(tmp_path, monkeypatch, [target, other, deity])
    entries = library.load()
    lit = library.place(target, (0, 0, 500, 1000))
    m = library.match_back_panel((0, 0, 500, 1000), lit, entries)
    assert m is not None and m.entry.id == "t:1" and m.score > 0.8
    junk = [box(10, 10, 60, 40)]
    assert library.match_back_panel((0, 0, 500, 1000), junk, entries) is None


def test_missing_library_is_a_no_op(tmp_path, monkeypatch):
    monkeypatch.setenv("MANDIR_LIBRARY_DIR", str(tmp_path / "nowhere"))
    library.load.cache_clear()
    assert library.load() == () and library.match_back_panel((0, 0, 100, 100), [box(0, 0, 10, 10)]) is None


def test_a_chosen_library_panel_is_cut_into_the_back_panel_symmetrically(tmp_path, monkeypatch):
    _install(tmp_path, monkeypatch, [_panel(0.5)])
    params = PARAMS.model_copy(update=dict(back=PanelDesign(pattern=Pattern.mandala, motif=Motif.om, cut=True), pillar_mm=0, back_library_id="t:1"))
    design = traced_design(build_design(params), _detection(parts=[]))
    back = next(c for c in design.components if c.key == "back")
    assert back.label == PartLabel.jaali_insert and back.holes and not back.carving
    assert not any(h.interiors for h in back.holes)
    cx = params.width_mm / 2
    total = sum(h.area for h in back.holes)
    mirrored = sum(affinity.scale(h, -1, 1, origin=(cx, 0)).intersection(unary_union_(back.holes)).area for h in back.holes)
    assert mirrored > 0.95 * total
    assert all(back.outline.contains(h) or back.outline.buffer(0.01).contains(h) for h in back.holes)
    unknown = traced_design(build_design(params.model_copy(update=dict(back_library_id="nope"))), _detection(parts=[]))
    assert next(c for c in unknown.components if c.key == "back")                        # unknown id: design still builds


def unary_union_(shapes):
    from shapely.ops import unary_union
    return unary_union(shapes)


def test_catalogue_lists_nearest_proportion_first_and_thumbnails_render():
    from app.design import library as lib
    from shapely.geometry import box
    square = lib.Entry("a", "back_panel", "s", "vector", 1.0, False, box(0, 0, 1, 1).difference(box(.3, .3, .7, .7)), 0.9)
    wide = lib.Entry("b", "back_panel", "s", "vector", 2.0, False, box(0, 0, 2, 1).difference(box(.3, .3, .7, .7)), 0.99)
    deity = lib.Entry("c", "back_panel", "s", "vector", 1.0, True, box(0, 0, 1, 1), 1.0)
    got = lib.catalogue("back_panel", aspect=1.9, entries=[square, wide, deity])
    assert [e.id for e in got] == ["b", "a"]
    svg = lib.thumbnail_svg(square)
    assert svg.startswith("<svg") and "evenodd" in svg
