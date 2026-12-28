import cv2
import numpy as np
from shapely.geometry import Polygon

from app.design.build_model import cut_pieces, grouped
from app.design.template import build_design
from app.design.trace import periodic_lattice, trace_lattice
from app.schemas import DesignParams, LatticeSpec, PanelDesign, Pattern


def _jaali(w=400, h=600, cols=8, rows=12, web=6, occlude=True):
    """Backlit lattice: bright apertures, dark webs, a solid medallion, and a dark 'bell' hanging over the right."""
    img = np.full((h, w), 230, np.uint8)
    for i in range(cols + 1):
        x = int(i * (w - 1) / cols)
        cv2.line(img, (x, 0), (x, h - 1), 60, web)
    for j in range(rows + 1):
        y = int(j * (h - 1) / rows)
        cv2.line(img, (0, y), (w - 1, y), 60, web)
    cv2.circle(img, (w // 2, h // 2), 80, 70, -1)
    if occlude:
        cv2.rectangle(img, (int(0.7 * w), 40), (int(0.85 * w), 160), 40, -1)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def test_traced_cells_follow_the_lattice_and_are_mirror_symmetric():
    tr = trace_lattice(_jaali())
    assert tr is not None and tr.medallions and abs(tr.medallions[0][0] - 0.5) < 0.02
    cells = [Polygon(r) for r in tr.cells]
    assert 70 <= len(cells) <= 100  # 96 cells less those under the medallion
    # A cell seen on one side has its mirror on the other (the occluded cells come back from the clean side).
    for c in cells:
        m = Polygon([(1 - x, y) for x, y in c.exterior.coords])
        assert max(c2.intersection(m).area for c2 in cells) > 0.8 * c.area
    assert 0.01 < tr.web < 0.025  # 6 px webs on a 400 px board


def test_periodic_lattice_measures_the_repeat():
    img = np.full((80, 600), 60, np.uint8)
    for x in range(10, 600, 24):
        for y in (20, 60):
            cv2.circle(img, (x, y), 6, 230, -1)
            cv2.circle(img, (x + 12, y - 20 if y == 60 else y + 20), 6, 230, -1)
    pl = periodic_lattice(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))
    assert pl is not None and pl.holes
    pitch = sorted(np.hypot(v[0] * 600, v[1] * 80) for v in (pl.v1, pl.v2))
    assert all(abs(p - np.hypot(12, 20)) < 2 for p in pitch)  # primitive vectors (±12, 20)


def test_traced_and_lattice_patterns_render_cuttable_apertures():
    traced = [[(x0, y0), (x0 + 0.1, y0), (x0 + 0.1, y0 + 0.08), (x0, y0 + 0.08)]
              for x0 in np.arange(0.02, 0.9, 0.12) for y0 in np.arange(0.02, 0.9, 0.1)]
    p = DesignParams(back=PanelDesign(pattern=Pattern.traced, traced=traced, web_mm=4, medallion=(0.5, 0.5, 0.2)),
                     tier=PanelDesign(pattern=Pattern.lattice, web_mm=3,
                                      lattice=LatticeSpec(v1_mm=(12, 10), v2_mm=(-12, 10), holes=[[(0.3, 0.5), (0.5, 0.3), (0.7, 0.5), (0.5, 0.7)]])))
    d = build_design(p)
    back = next(c for c in d.components if c.key == "back")
    assert len(back.holes) > 30 and all(back.outline.contains(h) for h in back.holes)
    assert all(not h.buffer(-1.5).is_empty for h in back.holes)  # a 3 mm bit fits every aperture
    tier = next(c for c in d.components if c.key == "tier_1")
    assert len(tier.holes) > 20


def test_pillars_and_arch_are_one_cut_piece():
    d = build_design(DesignParams(valance="arch", pillar_mm=80))
    pieces = {p.name: p for p in cut_pieces(d)}
    assert "Front frame (pillars + arch, one piece)" in pieces
    assert not {"Left pillar", "Right pillar", "Valance"} & set(pieces)
    frame = pieces["Front frame (pillars + arch, one piece)"]
    assert frame.outline.geom_type == "Polygon" and frame.size[0] > 1000
    assert grouped(build_design(DesignParams(valance="none")))[1] == []  # pillars alone are not joined


def test_motif_on_plain_board_keeps_its_place_and_proportions():
    from shapely.geometry import box
    from app.design.trace import _finish
    cells = [box(0.40 + 0.05 * i, 0.45, 0.43 + 0.05 * i, 0.55) for i in range(4)]  # small centred motif
    tr = _finish(cells, [], True, 4.0, 400)
    xs = [x for r in tr.cells for x, _ in r]
    assert min(xs) > 0.35 and max(xs) < 0.6  # not stretched to the board
