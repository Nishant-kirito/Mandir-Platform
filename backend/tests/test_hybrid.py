"""The hybrid design puts the photo's crown outline, figures and carving onto the parametric template."""
import cv2
import numpy as np
from shapely.geometry import Point, box
from shapely.ops import unary_union

from app.design.build_model import cut_pieces, model_geometry
from shapely.geometry import Polygon

from app.design.hybrid import _cornice_row, traced_design
from app.design.template import build_design
from app.schemas import DesignParams, DetectedPart, Detection, Motif, PanelDesign, PartLabel, Pattern

W_PX, H_PX = 800, 1000
PARAMS = DesignParams(
    width_mm=800, height_mm=1000, depth_mm=300, thickness_mm=18, plinth_mm=0, base_mm=150, drawers_across=2,
    pillar_mm=80, pillar_motif=Motif.om, valance="none", canopy_mm=30, crown_tiers=2, shikhar="pyramid", shikhar_mm=200,
    finials=True, side_panels="none", back=PanelDesign(pattern=Pattern.plain, motif=Motif.none),
)


def _silhouette():
    """Body 800 wide from y=300 down, cornice band at y=280-300, and a spiky crown above it (pixels, y down)."""
    return [(0, 1000), (0, 280), (150, 280), (200, 150), (260, 230), (400, 5), (540, 230), (600, 150), (650, 280),
            (800, 280), (800, 1000)]


def _square(cx, cy, r):
    return [(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)]


def _detection(**overrides):
    parts = [DetectedPart(id="p1", label=PartLabel.ornament, source="auto", polygon_px=_square(400, 120, 40))]
    # 10 small flower-like contours down the left pillar (x 0..80 px).
    jaali = [_square(40, 450 + 40 * k, 8) for k in range(10)]
    det = dict(subject_bbox_px=(0, 0, W_PX, H_PX), image_width=W_PX, image_height=H_PX, parts=parts,
               jaali_px=jaali, hole_like=[False] * len(jaali), silhouette_px=_silhouette())
    det.update(overrides)
    return Detection(**det)


def test_cornice_is_found_from_the_silhouette_width():
    assert 270 <= _cornice_row(Polygon(_silhouette()), (H_PX, W_PX)) <= 285


def test_crown_is_the_traced_silhouette_not_the_preset_tiers():
    template = build_design(PARAMS)
    assert any(c.role == "shikhar" for c in template.components)
    design = traced_design(template, _detection())
    roles = {c.role for c in design.components}
    assert "crown_traced" in roles and not roles & {"tier", "shikhar", "finial", "kalash"}
    crown = next(c for c in design.components if c.role == "crown_traced")
    assert crown.outline.bounds[3] > 0.95 * PARAMS.height_mm            # reaches the finial
    assert crown.outline.bounds[1] >= max(c.outline.bounds[3] for c in template.components if c.role == "pillar") - 1
    assert crown.outline.contains(Point(400, 900))                      # the central peak is solid
    assert not crown.outline.contains(Point(280, 900))                  # ...and the dip beside it is not (not a plain box)


def test_figures_are_addons_pillars_are_addons_and_unpaired_props_are_dropped():
    template = build_design(PARAMS)
    assert any(c.role == "pillar" and c.cut for c in template.components)
    lamp = DetectedPart(id="lamp", label=PartLabel.ornament, source="auto", polygon_px=_square(60, 700, 40))   # no twin
    pair = [DetectedPart(id=f"b{i}", label=PartLabel.ornament, source="auto", polygon_px=_square(x, 300, 40)) for i, x in ((0, 200), (1, 600))]   # above the body: on the crown
    design = traced_design(template, _detection(parts=[lamp, *pair]))
    figures = [c for c in design.components if c.role == "addon"]
    assert len(figures) == 2 and all(not c.cut and c.label == PartLabel.ornament for c in figures)
    a, b = sorted(figures, key=lambda c: c.outline.centroid.x)
    assert abs(a.outline.centroid.x + b.outline.centroid.x - PARAMS.width_mm) < 1e-6     # exact mirrors about the centre line
    assert all(not c.cut for c in design.components if c.role == "pillar")               # pillars: reference only
    kinds = [k for _, k, _, _ in design.addons]
    assert kinds.count("addon") == 2 + 2                                                  # two figures + two pillars
    names = {pc.name for pc in cut_pieces(design)}
    assert not any("figure" in n.lower() or "pillar" in n.lower() for n in names)         # never sent to the CNC
    assert "Crown (traced from photo)" in names
    assert any("Deities" in n for n in design.notes)


def _photo():
    return np.full((H_PX, W_PX, 3), 240, np.uint8)


def _mm_to_px(x, y):
    return x * W_PX / PARAMS.width_mm, H_PX - y * H_PX / PARAMS.height_mm


def test_carving_pockets_are_read_from_the_photo_per_board_and_mirrored():
    template = build_design(PARAMS)
    drawers = sorted((c for c in template.components if c.role == "drawer"), key=lambda c: c.outline.centroid.x)
    assert len(drawers) == 2
    img = _photo()
    x0, y0, x1, y1 = drawers[0].outline.bounds
    for k in range(8):  # 8 dark inlay dots, on the LEFT drawer only
        cx, cy = _mm_to_px(x0 + 50 + 30 * k, (y0 + y1) / 2 + 10)
        cv2.circle(img, (int(cx), int(cy)), 6, (30, 60, 30), -1)
    px, py = _mm_to_px(40, 450)
    cv2.circle(img, (int(px), int(py)), 8, (30, 60, 30), -1)    # ...and a dot on a pillar (skipped board)
    design = traced_design(template, _detection(parts=[]), img)
    left, right = (next(c for c in design.components if c.key == d.key) for d in drawers)
    assert len(left.carving) == 8 and len(right.carving) == 8   # the right side was never seen: mirrored
    cx = PARAMS.width_mm / 2
    assert sorted(round(2 * cx - q.centroid.x, 0) for q in right.carving) == sorted(round(q.centroid.x, 0) for q in left.carving)
    before = {c.key: len(c.carving) for c in template.components}
    assert all(len(c.carving) == before[c.key] for c in design.components if c.role == "pillar")  # no pocket on skipped boards
    assert traced_design(template, _detection(parts=[]), None).components    # without the photo: no carving, still valid


def test_lit_pattern_on_the_back_panel_becomes_cut_through_holes_with_islands_kept():
    # (a lattice back, not a mandala with an Om: that one is now built from the library, see the medallion tests)
    params = PARAMS.model_copy(update=dict(back=PanelDesign(pattern=Pattern.grid, motif=Motif.none, cut=True), pillar_mm=0))
    template = build_design(params)
    back = next(c for c in template.components if c.key == "back")
    assert back.label == PartLabel.jaali_insert
    img = np.full((H_PX, W_PX, 3), 200, np.uint8)
    bx0, by0, bx1, by1 = back.outline.bounds
    cxp, cyp = _mm_to_px((bx0 + bx1) / 2, (by0 + by1) / 2)
    cv2.circle(img, (int(cxp), int(cyp)), 90, (250, 250, 235), -1)       # the lit medallion...
    cv2.circle(img, (int(cxp), int(cyp)), 30, (200, 200, 200), -1)       # ...with an island in the middle (a counter)
    det = _detection(parts=[])
    design = traced_design(build_design(params), det, img)
    back = next(c for c in design.components if c.key == "back")
    assert back.label == PartLabel.jaali_insert and back.holes and not back.carving
    medallion = max(back.holes, key=lambda q: q.area)
    assert not any(h.interiors for h in back.holes)                      # islands are bridged to the board, never loose
    medallion_area, island_area = np.pi * 90 ** 2, np.pi * 30 ** 2          # 1 px = 1 mm in this fixture
    assert sum(h.area for h in back.holes) < medallion_area - 0.8 * island_area   # the island is not cut away
    assert sum(h.area for h in back.holes) > 0.85 * (medallion_area - island_area)  # ...and the lit ring is


def test_a_mandala_on_the_back_panel_and_an_inlay_strip_on_a_pillar_are_not_cast_figures():
    template = build_design(PARAMS)
    back = next(c for c in template.components if c.key == "back")
    pillar = next(c for c in template.components if c.key == "pillar_l")
    bx0, by0, bx1, by1 = back.outline.bounds
    px0, py0, px1, py1 = pillar.outline.bounds
    inv = lambda x, y: (x * W_PX / PARAMS.width_mm, H_PX - y * H_PX / PARAMS.height_mm)   # noqa: E731
    def part(pid, x0, y0, x1, y1):
        a, b = inv(x0, y1), inv(x1, y0)
        return DetectedPart(id=pid, label=PartLabel.ornament, source="auto", polygon_px=[(a[0], a[1]), (b[0], a[1]), (b[0], b[1]), (a[0], b[1])])
    cx = (bx0 + bx1) / 2
    mandala = part("m", cx - 100, (by0 + by1) / 2 - 100, cx + 100, (by0 + by1) / 2 + 100)
    strip = part("s", px0 + 20, py0 + 100, px0 + 55, py0 + 380)
    strip_r = part("s2", PARAMS.width_mm - px0 - 55, py0 + 100, PARAMS.width_mm - px0 - 20, py0 + 380)
    design = traced_design(template, _detection(parts=[mandala, strip, strip_r]))
    assert not [c for c in design.components if c.role == "addon"]


def test_template_is_returned_unchanged_without_a_detection_or_on_error():
    template = build_design(PARAMS)
    assert traced_design(template, None) is template
    broken = _detection(silhouette_px=[(0, 0), (1, 1)])   # too few points to be a polygon
    out = traced_design(template, broken)
    assert {c.role for c in out.components} >= {"pillar", "drawer"}      # still a valid design
    assert not any(c.role == "crown_traced" for c in out.components)


def test_pockets_over_an_existing_cut_through_are_not_carved_again():
    template = build_design(PARAMS)
    drawer = next(c for c in template.components if c.role == "drawer")
    x0, y0, x1, y1 = drawer.holes[0].bounds
    img = _photo()
    for k in range(4):   # dots right over the finger slot, plus some elsewhere on the drawer so the board has a pattern
        cx, cy = _mm_to_px((x0 + x1) / 2 + (k - 1.5) * 8, (y0 + y1) / 2)
        cv2.circle(img, (int(cx), int(cy)), 3, (30, 60, 30), -1)
    design = traced_design(template, _detection(parts=[]), img)
    out = next(c for c in design.components if c.key == drawer.key)
    assert all(not q.intersects(drawer.holes[0]) for q in out.carving)


def test_an_asymmetric_glyph_on_the_centre_line_is_kept_but_other_pockets_are_mirrored():
    from app.design.hybrid import _mirror_on_axis
    cx, width = 400.0, 800.0
    ell = Polygon([(380, 400), (440, 400), (440, 420), (400, 420), (400, 480), (380, 480)])      # an "L": not symmetric
    flower = box(150, 400, 190, 440)                                                          # one side only, far from the axis
    out = _mirror_on_axis([ell, flower], cx, width)
    assert any(abs(q.area - ell.area) < 1e-6 and abs(q.centroid.x - ell.centroid.x) < 1e-6 for q in out)   # the L is untouched
    xs = sorted(round(q.centroid.x) for q in out if q.area < 1700 and abs(q.centroid.x - cx) > 100)
    assert xs == [170, 630]                                                                    # the flower now has a twin


def test_enforce_symmetry_makes_pairs_and_centre_boards_exact_mirrors():
    from app.design.symmetry_audit import design_symmetry, enforce_symmetry
    template = build_design(PARAMS)
    drawers = sorted((c for c in template.components if c.role == "drawer"), key=lambda c: c.outline.centroid.x)
    left, right = drawers
    cx = PARAMS.width_mm / 2
    x0, y0, x1, y1 = left.outline.bounds
    left.carving = [box(x0 + 20, y0 + 20, x0 + 60, y0 + 50), box(x0 + 80, y0 + 20, x0 + 120, y0 + 50)]
    right.carving = [box(right.outline.bounds[0] + 10, y0 + 20, right.outline.bounds[0] + 30, y0 + 40)]   # a different, poorer reading
    before = design_symmetry(template)
    assert before.score < 0.99
    design, after = enforce_symmetry(template)
    assert after.score > before.score
    assert after.per_component[left.key] > 0.999 and after.per_component[right.key] > 0.999   # (an Om-like glyph on the axis stays as drawn)
    a = unary_union(left.carving)
    b = unary_union(right.carving)
    assert a.symmetric_difference(affinity_mirror(b, cx)).area < 1e-6        # the better-detailed (left) side wins
    assert len(left.carving) == 2


def affinity_mirror(g, cx):
    from shapely import affinity
    return affinity.scale(g, -1, 1, origin=(cx, 0))


def test_an_unpaired_off_axis_board_is_reported_not_changed():
    from app.design.symmetry_audit import enforce_symmetry
    template = build_design(PARAMS)
    pillar = next(c for c in template.components if c.key == "pillar_l")
    template.components = [c for c in template.components if c.key != "pillar_r"]
    outline_before = pillar.outline.wkt
    _, audit = enforce_symmetry(template)
    assert "pillar_l" in audit.unpaired and pillar.outline.wkt == outline_before


def test_a_protected_glyph_on_the_axis_is_never_mirrored_but_tiny_specks_are():
    from shapely.geometry import Point, Polygon, box
    from app.design.hybrid_symmetry import mirror_on_axis

    cx, width = 450.0, 900.0
    om = Polygon([(430, 780), (470, 780), (470, 800), (445, 800), (445, 830), (430, 830)])   # lopsided, ~100 mm wide zone
    speck = box(455, 500, 462, 510)                                                          # 70 mm2 of tracing noise
    kept = mirror_on_axis([om, speck], cx, width, protect=Point(cx, 805).buffer(60))
    assert any(abs(q.area - om.area) < 1e-6 and q.equals(om) for q in kept)                  # the Om is untouched
    assert sum(1 for q in kept if q.bounds[1] > 495 and q.bounds[3] < 515) >= 1
    left = [q for q in kept if q.centroid.y < 520 and q.centroid.x < cx]
    right = [q for q in kept if q.centroid.y < 520 and q.centroid.x > cx]
    assert left and right                                                                    # the speck became a symmetric pair


def test_the_back_panel_medallion_is_built_with_an_upright_om_and_even_petal_rings(monkeypatch):
    """With no ring stamp in the library the medallion falls back to the built petal rings (hermetic: no library on disk)."""
    from app.design import stamps
    monkeypatch.setattr(stamps, "load", lambda path=None: ())
    from shapely.geometry import box
    from app.design.hybrid import _construct_medallion
    from app.design.template import Component
    from app.schemas import DesignParams, Motif, PanelDesign, PartLabel

    p = DesignParams(back=PanelDesign(pattern="traced", motif=Motif.om, medallion=(0.5, 0.5, 0.23), web_mm=6.0))
    board = Component("back", "Back", "back", PartLabel.jaali_insert, "front", box(250, 340, 650, 1140))
    noisy = [box(430, 700, 436, 706)]                                                          # traced junk inside the medallion
    out = _construct_medallion(board, noisy, p)
    assert board.protect is not None and len(out) > 30
    assert not any(q.equals(noisy[0]) for q in out)                                            # replaced by the construction
    petals = [q for q in out if not board.protect.contains(q.centroid)]
    from app.design.hybrid_symmetry import mirror
    union = __import__("shapely.ops", fromlist=["unary_union"]).unary_union(petals)
    twin = mirror(union, 450.0)
    assert union.intersection(twin).area / union.union(twin).area > 0.97                       # the ring is exactly symmetric


def test_chiral_motifs_are_never_flipped_even_when_a_mirror_is_asked_for():
    from shapely.ops import unary_union
    from app.design.motifs import place
    from app.schemas import Motif

    for m in (Motif.om, Motif.swastika):
        a, b = unary_union(place(m, 0, 0, 100, 100)), unary_union(place(m, 0, 0, 100, 100, mirror=True))
        assert a.symmetric_difference(b).area < 1e-6
    flipped = unary_union(place(Motif.peacock, 0, 0, 100, 100, mirror=True))
    assert unary_union(place(Motif.peacock, 0, 0, 100, 100)).symmetric_difference(flipped).area > 1.0   # others still flip


def test_isolated_specks_are_cleared_but_a_uniform_repeat_of_small_apertures_stays():
    from shapely.geometry import box
    from app.design.hybrid import _drop_specks

    board = 300_000.0                                              # limit = 450 mm2
    specks = [box(10 * i, 5, 10 * i + 3 + i % 4, 8 + i % 5) for i in range(1, 8)]          # varied tiny shapes
    holes = [box(20 * k, 100, 20 * k + 14, 114) for k in range(8)]                          # 8 equal 196 mm2 apertures
    big = [box(0, 200, 60, 260)]
    out = _drop_specks(specks + holes + big, board)
    assert all(h in out for h in holes) and big[0] in out
    assert not any(s in out for s in specks)


def test_an_om_without_a_found_medallion_is_still_swapped_for_the_library_om():
    from shapely.geometry import box
    from app.design.hybrid import _library_om
    from app.design.template import Component
    from app.schemas import DesignParams, Motif, PanelDesign, PartLabel

    p = DesignParams(back=PanelDesign(pattern="traced", motif=Motif.om))
    board = Component("back", "Back", "back", PartLabel.jaali_insert, "front", box(250, 340, 650, 1140))
    traced_om = [box(445, 700, 495, 760), box(410, 770, 450, 800)]       # a lopsided traced glyph near the axis, 4,200 mm2
    out = _library_om(board, traced_om + [box(300, 400, 320, 420)], p)
    assert board.protect is not None and not any(q.equals(traced_om[0]) for q in out)
    assert box(300, 400, 320, 420) in out or any(q.bounds == (300, 400, 320, 420) for q in out)    # unrelated shapes stay
    assert _library_om(Component("back", "B", "back", PartLabel.jaali_insert, "front", box(250, 340, 650, 1140)), [box(300, 400, 320, 420)], p) == [box(300, 400, 320, 420)]


def test_a_single_slanted_artwork_on_the_back_panel_is_kept_as_drawn_not_mirrored():
    from shapely import affinity
    from shapely.geometry import box
    from app.design.hybrid import _focus_art, _is_asymmetric_art

    feather = affinity.rotate(box(380, 600, 440, 1000), 20, origin=(410, 800))               # slanted and off the axis
    scribble = [box(400 + 5 * i, 700 + 9 * i, 404 + 5 * i, 706 + 9 * i) for i in range(8)]  # fragments inside it
    chain = box(250, 700, 256, 900)                                                          # a bell chain far to one side
    assert _is_asymmetric_art([feather, chain], 450.0)
    assert not _is_asymmetric_art([box(380, 600, 420, 1000), box(480, 600, 520, 1000)], 450.0)   # a symmetric pair is mirrored
    kept = _focus_art([feather, chain] + scribble)
    assert len(kept) == 1 and kept[0].area > 0.9 * feather.area                              # the outline only: no scribble, no chain
    vine_pair = [box(300, 600, 330, 900), box(570, 600, 600, 900), box(100, 100, 110, 110)]
    assert _focus_art(vine_pair) == vine_pair                                                # no dominant artwork: untouched


def test_back_extraction_is_limited_to_the_clear_back_panel_and_leaves_out_bells_and_lamps():
    import numpy as np
    from app.design.hybrid import _clear_back_region
    from app.schemas import DetectedPart, Detection, PartLabel

    def part(i, label, x0, y0, x1, y1):
        return DetectedPart(id=f"p{i}", label=PartLabel(label), polygon_px=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    det = Detection(subject_bbox_px=(0, 0, 400, 400), image_width=400, image_height=400, jaali_px=[],
                    parts=[part(1, "back_panel", 100, 50, 300, 350), part(2, "ornament", 120, 100, 150, 160)])
    board = np.zeros((400, 400), bool)
    board[20:380, 20:380] = True                                       # the template back spans the whole interior
    out = _clear_back_region(board, det)
    assert out[200, 200] and not out[200, 50]                          # pillars' area is out
    assert not out[130, 135] and out[300, 200]                         # the bell is out, the panel is in
    assert _clear_back_region(board, None) is board                    # no detection: unchanged


def test_a_wide_decorated_band_is_not_a_cast_figure_so_its_lettering_stays_carving():
    from shapely.geometry import box
    from app.design.hybrid import _figures
    from app.design.template import Component
    from app.pipeline.calibration import PixelToMM
    from app.schemas import DesignParams, DetectedPart, Detection, PartLabel

    def ornament(i, x0, y0, x1, y1):
        return DetectedPart(id=f"p{i}", label=PartLabel.ornament, polygon_px=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    p = DesignParams(width_mm=900, height_mm=1200)
    det = Detection(subject_bbox_px=(0, 0, 900, 1200), image_width=900, image_height=1200, jaali_px=[],
                    parts=[ornament(1, 60, 20, 840, 140), ornament(2, 100, 900, 160, 960), ornament(3, 740, 900, 800, 960)])
    cal = PixelToMM((0, 0, 900, 1200), 900, 1200)
    crown = Component("crown_traced", "Crown", "crown_traced", PartLabel.crown, "front", box(16, 1060, 884, 1200))
    figures = _figures(det, cal, box(0, 0, 900, 1200), p, [crown])
    widths = sorted(round(f.bounds[2] - f.bounds[0]) for f in figures)
    assert widths and max(widths) < 100                      # the two real figures stay; the 780 mm band is not one


def test_a_dark_artwork_on_a_bright_halo_becomes_its_own_piece_with_its_openings_and_is_never_mirrored():
    import cv2
    import numpy as np
    from shapely.geometry import box
    from app.design.hybrid import _applique_piece
    from app.design.symmetry_audit import enforce_symmetry
    from app.design.template import Component, Design
    from app.pipeline.calibration import PixelToMM
    from app.schemas import DesignParams, PartLabel

    img = np.full((400, 400, 3), 245, np.uint8)
    pts = np.array([[200, 60], [260, 200], [230, 330], [170, 330], [150, 200]], np.int32)   # a lopsided dark piece...
    cv2.fillPoly(img, [pts], (60, 60, 70))
    for k in range(5):                                                                        # ...with bright openings cut through it
        cv2.circle(img, (190 + (k % 2) * 25, 130 + 40 * k), 9, (250, 235, 190), -1)
    p = DesignParams(width_mm=900, height_mm=1200)
    cal = PixelToMM((0, 0, 400, 400), 400, 400)
    back = Component("back", "Back", "back", PartLabel.jaali_insert, "front", box(0, 0, 400, 400), z_mm=-300)
    art = [box(140, 60, 270, 340)]                                                             # the lit blob the pattern step found
    got = _applique_piece(art, img, cal, back, p)
    assert got is not None
    piece, detached = got
    assert piece.asymmetric and piece.z_mm > back.z_mm and len(piece.holes) >= 4
    before = piece.outline.wkt
    design = Design(p, [piece], [])
    enforce_symmetry(design)
    assert piece.outline.wkt == before                                                         # never mirrored


def test_a_jaali_region_marked_in_the_editor_is_cut_through_and_coexists_with_carving_on_the_same_crown():
    from app.design.template import Component  # noqa: F401

    img = np.full((H_PX, W_PX, 3), 215, np.uint8)
    for k in range(5):                                                       # a row of lit apertures on the crown band
        cv2.rectangle(img, (300 + 40 * k, 200), (320 + 40 * k, 240), (252, 252, 240), -1)
    for k in range(4):                                                       # and darker scroll marks lower on the crown
        cv2.circle(img, (330 + 50 * k, 255), 7, (150, 120, 90), -1)
    marked = DetectedPart(id="u1", label=PartLabel.jaali_insert, source="user", polygon_px=[(280, 190), (520, 190), (520, 250), (280, 250)])
    det = _detection(parts=[DetectedPart(id="p1", label=PartLabel.ornament, source="auto", polygon_px=_square(400, 120, 40)), marked])
    design = traced_design(build_design(PARAMS), det, img)
    crown = next(c for c in design.components if c.role == "crown_traced")
    assert crown.holes, "the marked jaali region should be cut through"
    assert any("jaali region" in n for n in design.notes)
    cut = unary_union(crown.holes)
    assert not any(q.intersects(cut) and q.intersection(cut).area > 0.5 * q.area for q in crown.carving)   # no pocket inside a cut
    # without the part, the same photo gives no jaali
    plain = traced_design(build_design(PARAMS), _detection(), img)
    assert not next(c for c in plain.components if c.role == "crown_traced").holes


def test_a_grouped_crown_with_jaali_and_carving_members_is_one_board_holding_both():
    img = np.full((H_PX, W_PX, 3), 215, np.uint8)
    for k in range(5):
        cv2.rectangle(img, (300 + 40 * k, 200), (320 + 40 * k, 240), (252, 252, 240), -1)      # lit apertures (the jaali member)
    for k in range(4):
        cv2.circle(img, (330 + 50 * k, 262), 7, (150, 120, 90), -1)                            # scroll marks (the carving member)
    jaali = DetectedPart(id="j", label=PartLabel.jaali_insert, source="user", polygon_px=[(280, 190), (520, 190), (520, 250), (280, 250)])
    scroll = DetectedPart(id="s", label=PartLabel.scroll, source="auto", polygon_px=[(280, 252), (520, 252), (520, 275), (280, 275)])
    group = DetectedPart(id="g1", label=PartLabel.crown, source="user", polygon_px=[(280, 190), (520, 190), (520, 275), (280, 275)],
                         members=[jaali, scroll])
    det = _detection(parts=[DetectedPart(id="p1", label=PartLabel.ornament, source="auto", polygon_px=_square(400, 120, 40)), group])
    design = traced_design(build_design(PARAMS), det, img)
    crowns = [c for c in design.components if c.role == "crown_traced"]
    assert len(crowns) == 1 and crowns[0].holes and crowns[0].carving    # jaali and carving live on the same crown board


def test_an_ornate_traced_part_the_template_has_no_board_for_becomes_a_board_with_its_mirror_twin():
    from app.design.hybrid import _traced_boards
    from app.design.template import Component  # noqa: F401
    from app.pipeline.calibration import PixelToMM

    img = np.full((H_PX, W_PX, 3), 225, np.uint8)
    for k in range(6):                                                            # scroll marks on the left wing only
        cv2.circle(img, (60 + 22 * k, 120), 8, (120, 90, 60), -1)
    left_wing = DetectedPart(id="w1", label=PartLabel.scroll, source="auto", polygon_px=[(30, 80), (230, 80), (230, 170), (30, 170)])
    plain = DetectedPart(id="x1", label=PartLabel.panel, source="auto", polygon_px=[(300, 400), (500, 400), (500, 500), (300, 500)])   # no carving
    det = _detection(parts=[left_wing, plain])
    template = build_design(PARAMS)
    comps = list(template.components)
    notes: list = []
    cal = PixelToMM((0, 0, W_PX, H_PX), PARAMS.width_mm, PARAMS.height_mm)
    n = _traced_boards(comps, det, img, cal, PARAMS, box(0, 0, PARAMS.width_mm, PARAMS.height_mm), notes)
    traced = [c for c in comps if c.role == "traced"]
    assert n == 2 and len(traced) == 2                                           # the ornate wing and its mirrored twin; the plain panel gets none
    left, right = sorted(traced, key=lambda c: c.outline.centroid.x)
    assert left.provenance == ["w1"] and right.provenance == ["w1"] and left.carving and len(left.carving) == len(right.carving)
    assert abs((left.outline.centroid.x + right.outline.centroid.x) / 2 - PARAMS.width_mm / 2) < 1.0


def test_the_back_panel_is_never_mirrored_and_a_panel_on_it_does_not_become_a_second_board_with_a_duplicate_om():
    from shapely.ops import unary_union
    from app.design.symmetry_audit import enforce_symmetry

    params = PARAMS.model_copy(update=dict(back=PanelDesign(pattern=Pattern.mandala, motif=Motif.om, cut=True), pillar_mm=0))
    template = build_design(params)
    back = next(c for c in template.components if c.key == "back")
    bx0, by0, bx1, by1 = back.outline.bounds
    img = np.full((H_PX, W_PX, 3), 215, np.uint8)
    cx, cy = (bx0 + bx1) / 2, 1000 - (by0 + by1) / 2
    cv2.circle(img, (int(cx), int(cy)), 110, (250, 250, 240), -1)
    for k in range(5):                                                    # a lopsided glyph in the disc: it must not be copied to the other side
        cv2.rectangle(img, (int(cx) - 40 + 12 * k, int(cy) - 30 + 9 * k), (int(cx) - 25 + 12 * k, int(cy) - 10 + 9 * k), (90, 70, 50), -1)
    disc = DetectedPart(id="d", label=PartLabel.panel, source="auto", polygon_px=_square(cx, cy, 115))
    det = _detection(parts=[DetectedPart(id="p1", label=PartLabel.ornament, source="auto", polygon_px=_square(400, 120, 40)), disc])
    design = traced_design(template, det, img)
    assert not [c for c in design.components if c.role == "traced" and c.provenance == ["d"]]      # no second board over the back panel
    back = next(c for c in design.components if c.key == "back")
    assert back.asymmetric
    before = unary_union(back.holes).wkt if back.holes else ""
    enforce_symmetry(design)
    assert (unary_union(back.holes).wkt if back.holes else "") == before                           # the audit leaves the back panel alone


def test_overlapping_cuts_are_merged_so_nothing_is_cut_twice_and_disjoint_ones_are_untouched():
    from app.design.hybrid import dissolve_overlaps

    a, b = box(0, 0, 40, 40), box(20, 10, 70, 50)        # overlap
    c = box(200, 0, 230, 30)                              # far away
    out = dissolve_overlaps([a, b, c])
    assert len(out) == 2 and abs(sum(q.area for q in out) - (a.union(b).area + c.area)) < 1e-6
    assert not any(p.intersection(q).area > 0.5 for i, p in enumerate(out) for q in out[i + 1:])
    separate = [box(0, 0, 10, 10), box(10, 0, 20, 10), box(40, 0, 50, 10)]                # touching only
    assert dissolve_overlaps(separate) == separate


def test_traced_om_is_moved_across_never_flipped():
    """A lopsided symbol-sized shape (a traced Om) lands on the mirrored board at the mirrored position but keeps its hand."""
    from shapely.geometry import Polygon
    from shapely import affinity
    from app.design.hybrid_symmetry import has_hand, mirror_shapes

    width, cx = 900.0, 450.0
    glyph = Polygon([(100, 100), (130, 100), (130, 112), (112, 112), (112, 135), (100, 135)])   # an L: lopsided, compact
    assert has_hand(glyph, width)
    moved = mirror_shapes([glyph], cx, width)[0]
    assert abs((moved.bounds[0] + moved.bounds[2]) / 2 - (2 * cx - (glyph.bounds[0] + glyph.bounds[2]) / 2)) < 1e-6   # at the mirrored position
    shifted = affinity.translate(glyph, (moved.bounds[0] - glyph.bounds[0]), 0)
    assert shifted.symmetric_difference(moved).area < 1e-6                     # the same way round as the original
    bar = Polygon([(0, 0), (200, 0), (200, 10), (0, 10)])
    assert not has_hand(bar, width)                                            # a long vine mirrors normally


def test_the_medallion_ring_comes_from_a_library_wreath_and_the_om_fits_its_opening(monkeypatch):
    from shapely.geometry import Point, box
    from shapely.ops import unary_union
    from app.design import stamps
    from app.design.hybrid import _construct_medallion
    from app.design.template import Component
    from app.schemas import DesignParams, Motif, PanelDesign, PartLabel

    ring = stamps.normalise(Point(0.5, 0.5).buffer(0.5).difference(Point(0.5, 0.5).buffer(0.3)), y_down=False)
    stamp = stamps.Stamp("t/wreath", "wreath", "wreath", "t", "free", "vector", 1.0, 0.2, 1.0, ring)
    monkeypatch.setattr(stamps, "load", lambda path=None: (stamp,))
    p = DesignParams(back=PanelDesign(pattern="mandala", motif=Motif.om, web_mm=6.0))            # "mandala with an Om", no disc found
    board = Component("back", "Back", "back", PartLabel.jaali_insert, "front", box(250, 340, 650, 1140))
    out = _construct_medallion(board, [], p)
    assert "stamp:t/wreath" in board.provenance
    om = next(q for q in board.provenance if q.startswith("om:"))
    ox, oy, side = (float(v) for v in om[3:].split(","))
    ring_pieces = [q for q in out if q.bounds[2] - q.bounds[0] > 1.5 * side]
    om_pieces = [q for q in out if q.within(box(ox - 0.6 * side, oy - 0.6 * side, ox + 0.6 * side, oy + 0.6 * side))]
    assert ring_pieces and len(om_pieces) == 3                                                    # one ring, one Om (3 pieces)
    assert unary_union(ring_pieces).distance(Point(ox, oy)) > 0.5 * side                            # the Om sits in the open centre
    assert unary_union(out).within(board.outline)
