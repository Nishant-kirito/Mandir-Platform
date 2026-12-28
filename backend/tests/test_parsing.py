"""Curved shapes, background removal and coalescing — the parts of parsing ornate temples depend on."""
import math

import cv2
import numpy as np
from fastapi.testclient import TestClient
from shapely.geometry import Polygon

from app.main import create_app
from app.pipeline import parts as P
from app.pipeline.background import silhouette_from_probabilities
from app.pipeline.curves import fit_curved
from app.pipeline.regularize import regularize

from .conftest import PARTS, FakeSegmenter, encode, make_mandir_image


def arch_panel(n=60):
    """A 200 x 350 panel with a semicircular top (radius 100), like a mandir's central arch."""
    top = [(200 + 100 * math.cos(a), 150 - 100 * math.sin(a)) for a in np.linspace(math.pi, 0, n)]
    return [(100, 400), *top, (300, 400)]


def test_arch_keeps_its_arc_and_its_corners():
    outline, curved = fit_curved(arch_panel())
    assert curved > 0.3
    fitted = Polygon(outline)
    truth = Polygon(arch_panel(400))
    assert fitted.symmetric_difference(truth).area / truth.area < 0.02
    assert any(abs(x - 100) < 2 and abs(y - 400) < 2 for x, y in outline)  # sharp base corners survive


def test_straight_panel_is_not_curved():
    outline, curved = fit_curved([(0, 0), (200, 0), (200, 60), (0, 60)])
    assert curved == 0 and len(outline) == 4


def test_auto_shape_keeps_arches_but_squares_boards():
    assert regularize(arch_panel(), "auto", "back_panel")[1] == "curved"
    assert regularize([(0, 0), (200, 0), (200, 60), (0, 60)], "auto", "shelf")[1] == "rectangle"


def test_silhouette_is_largest_object_with_niches_filled():
    p = np.zeros((200, 200), np.float32)
    p[20:180, 40:160] = 1.0          # mandir
    p[60:120, 70:130] = 0.0          # a dark niche the saliency model missed
    p[5:15, 5:15] = 1.0              # a lamp on the wall
    sil = silhouette_from_probabilities([p], (200, 200))
    assert sil[90, 100] and not sil[10, 10] and not sil[100, 10]


def test_same_colour_fragments_merge_but_do_not_chain():
    img = np.full((200, 300, 3), 230, np.uint8)
    img[:, 200:] = (90, 60, 30)  # a wooden board on the right
    def rect(x0, y0, x1, y1):
        m = np.zeros((200, 300), bool)
        m[y0:y1, x0:x1] = True
        return m
    top, bottom = rect(10, 10, 60, 100), rect(10, 100, 60, 190)       # one pillar split by a band
    wood = rect(200, 100, 260, 190)                                     # touches nothing white
    merged = P.coalesce_fragments([top, bottom, wood], img, fg_area=300 * 200)
    assert len(merged) == 2 and any(m[50, 30] and m[150, 30] for m in merged)

    # A white L-shape chain: merging would create a sprawling, non-compact piece, so it stays apart.
    horiz, vert = rect(10, 10, 190, 40), rect(10, 40, 40, 190)
    assert len(P.coalesce_fragments([horiz, vert], img, fg_area=300 * 200)) == 2


def _rect(shape, x0, y0, x1, y1):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def test_same_colour_fragments_on_different_depth_planes_stay_apart():
    img = np.full((200, 300, 3), 230, np.uint8)  # white marble everywhere: colour cannot tell the planes apart
    top, bottom = _rect((200, 300), 10, 10, 60, 100), _rect((200, 300), 10, 100, 60, 190)
    flat = np.full((200, 300), 0.5, np.float32)
    assert len(P.coalesce_fragments([top, bottom], img, fg_area=300 * 200, depth=flat)) == 1

    stepped = flat.copy()
    stepped[100:, :] = 1.0  # the lower fragment stands forward of the upper one
    stepped[:10, :] = 0.0   # (gives the normalisation a full 0..1 range)
    assert len(P.coalesce_fragments([top, bottom], img, fg_area=300 * 200, depth=stepped)) == 2


def test_missing_mirror_twin_is_carved_out_of_a_bigger_part():
    from app.pipeline.symmetry import symmetrize

    shape, axis = (100, 200), 100.0
    left = _rect(shape, 10, 10, 50, 40)            # a clean left canopy half
    back = _rect(shape, 60, 10, 190, 90)           # the right half was fused into the back panel
    region = np.ones(shape, bool)
    masks, partner = symmetrize([left, back], axis, 0.9, region)
    twin = masks[partner[0]]
    assert partner[0] != 0 and twin[25, 170] and not twin[25, 80]       # carved at the mirrored spot
    assert masks[1][25, 80] and not masks[1][25, 170]                   # the back panel keeps the rest

    # Without a clearly symmetric mandir nothing is invented or cut.
    masks, partner = symmetrize([left, back], axis, 0.3, region)
    assert len(masks) == 2 and partner == [None, None]


def test_mirror_twins_share_a_label():
    from app.pipeline.run import pair_labels

    assert pair_labels(["pillar", "panel", "shelf"], [1, 0, None]) == ["pillar", "pillar", "shelf"]
    assert pair_labels(["panel", "panel"], [1, 0]) == ["panel", "panel"]


class FakeRecognizer:
    """Answers by crop shape, standing in for CLIP: tall crops are 'pillar', square ones 'deity', wide ones 'arch'."""

    def __init__(self):
        self.batches = 0

    def warmup(self):
        pass

    def classify(self, crop, prompts):
        h, w = crop.shape[:2]
        key = "pillar" if h > 2 * w else "deity" if 0.7 < w / h < 1.4 else "arch"
        return {k: (0.9 if k == key else 0.1 / (len(prompts) - 1)) for k in prompts}

    def classify_many(self, crops, prompts):
        self.batches += 1
        return [self.classify(c, prompts) for c in crops]


def test_generic_parts_are_named_by_what_they_look_like_without_touching_rule_labels():
    from app.pipeline.semantics import refine_labels

    img = np.full((600, 400, 3), 200, np.uint8)
    pillar = _rect((600, 400), 20, 100, 70, 460)      # tall and narrow: plausible pillar
    niche = _rect((600, 400), 150, 200, 230, 280)     # squarish: the fake model says 'deity' -> skipped (opening)
    arch = _rect((600, 400), 100, 20, 360, 90)        # wide: 'arch' becomes a valance
    ruled = _rect((600, 400), 100, 500, 300, 580)
    rec = FakeRecognizer()
    out = refine_labels(img, [pillar, niche, arch, ruled], ["panel", "panel", "panel", "drawer_front"], (0, 0, 400, 600), rec)
    assert out == ["pillar", "opening", "valance", "drawer_front"]   # deities are skipped (shown, never cut)
    assert rec.batches == 1                           # one batched call for all generic parts
    assert refine_labels(img, [pillar], ["panel"], (0, 0, 400, 600), None) == ["panel"]  # no recogniser: unchanged

    # An implausible shape is not accepted even when the model is sure (a squat 'pillar').
    squat = _rect((600, 400), 20, 300, 180, 420)
    class Sure(FakeRecognizer):
        def classify(self, crop, prompts):
            return {k: (0.95 if k == "pillar" else 0.05 / (len(prompts) - 1)) for k in prompts}
    assert refine_labels(img, [squat], ["panel"], (0, 0, 400, 600), Sure()) == ["panel"]


def test_evaluation_scores_a_symmetric_decomposition_above_a_lopsided_one():
    from app.pipeline.evaluate import evaluate_detection
    from app.schemas import DetectedPart, Detection, PartLabel

    def det(boxes):
        parts = [
            DetectedPart(id=f"p{i}", label=PartLabel(lbl), source="auto", polygon_px=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
            for i, (lbl, (x0, y0, x1, y1)) in enumerate(boxes)
        ]
        return Detection(subject_bbox_px=(0, 0, 200, 100), image_width=200, image_height=100, parts=parts,
                         jaali_px=[], hole_like=[])

    good = evaluate_detection(det([("pillar", (0, 0, 40, 100)), ("pillar", (160, 0, 200, 100)), ("back_panel", (40, 0, 160, 100))]))
    lopsided = evaluate_detection(det([("panel", (0, 0, 40, 100)), ("panel", (40, 0, 200, 100))]))
    assert good["pair_score"] > 0.9 > lopsided["pair_score"] + 0.3  # part-level symmetry (the outline is symmetric in both)
    assert good["panel_share"] == 0 and lopsided["panel_share"] == 1
    assert good["coverage"] == 1.0


def test_colourful_irregular_piece_is_an_ornament():
    img = np.full((300, 300, 3), 235, np.uint8)
    peacock = np.zeros((300, 300), bool)
    canvas = peacock.view(np.uint8)
    cv2.ellipse(canvas, (130, 200), (22, 70), 25, 0, 360, 1, -1)   # body + tail
    cv2.line(canvas, (150, 140), (185, 60), 1, 7)                  # thin neck
    cv2.circle(canvas, (190, 52), 11, 1, -1)                       # head
    img[peacock] = (30, 90, 140)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    label = P.classify(peacock, (0, 0, 300, 300), hsv, np.zeros((0, 2)), 0.9, None, fg_median_s=0.02)
    assert label == "ornament"


def test_oversized_region_is_refined_with_inner_candidates():
    fg = np.zeros((400, 400), bool)
    fg[20:380, 20:380] = True
    frame = fg.copy()
    frame[100:380, 100:300] = False  # pillars + cornice: one connected ring-ish region
    left, right, cornice = np.zeros_like(fg), np.zeros_like(fg), np.zeros_like(fg)
    left[100:380, 20:100] = True
    right[100:380, 300:380] = True
    cornice[20:100, 20:380] = True
    pieces = P.refine_region(frame, [(left, 0.4), (right, 0.4), (cornice, 0.3)], int(fg.sum()), None)
    assert len(pieces) == 3


class FakeForeground:
    def __init__(self, box):
        self.box = box

    def warmup(self):
        pass

    def silhouette(self, image):
        m = np.zeros(image.shape[:2], bool)
        x0, y0, x1, y1 = self.box
        m[y0:y1, x0:x1] = True
        return m


def test_background_is_excluded_end_to_end(settings):
    from .test_api import _wait

    img = make_mandir_image()
    for x in range(0, 36, 6):  # a striped curtain at the left edge, outside the mandir
        cv2.rectangle(img, (x, 0), (x + 3, 599), (60, 40, 30), -1)
    for y in range(20, 580, 12):  # curtain pattern that would otherwise look like a lattice
        for x in range(4, 34, 10):
            cv2.circle(img, (x, y), 2, (20, 15, 10), -1)

    class CurtainSegmenter(FakeSegmenter):
        def auto_segment(self, key, image_rgb, roi, foreground=None):
            curtain = np.zeros(image_rgb.shape[:2], bool)
            curtain[:, :36] = True
            return [(curtain, 0.99)] + [(m, 0.9) for m in super().auto_segment(key, image_rgb, roi, foreground)]

    mandir = (40, 30, 360, 572)
    with TestClient(create_app(settings, CurtainSegmenter(), foreground=FakeForeground(mandir))) as client:
        resp = client.post("/jobs", files={"file": ("m.png", encode(img), "image/png")}, data={"width_mm": "900", "height_mm": "1200"})
        job = _wait(client, resp.json()["id"])
        assert job["status"] == "succeeded", job
        result = job["result"]
        assert result["calibration"]["subject_bbox_px"] == list(mandir)
        assert result["silhouette_px"] and min(x for x, _ in result["silhouette_px"]) >= mandir[0] - 1
        for p in result["detected_parts"]:
            assert min(x for x, _ in p["polygon_px"]) >= mandir[0] - 1  # the curtain is not a part
        model = client.get(f"/jobs/{job['id']}/model").json()
        motifs = model["jaali_mm"] + model["carving_mm"]
        assert motifs and all(min(x for x, _ in m) >= 0 for m in motifs)  # no curtain dots as motifs


def test_self_intersecting_trace_is_repaired_not_dropped():
    # A figure-eight with a dangling spur: make_valid returns a GeometryCollection containing a MultiPolygon.
    bowtie = [(0, 0), (100, 100), (100, 0), (0, 100), (0, 0), (-30, 0), (0, 0)]
    poly, _ = regularize(bowtie, "auto", "panel")
    assert poly is not None and poly.area > 1000


def test_a_tall_ring_around_an_opening_is_a_frame_not_a_back_panel():
    import cv2
    import numpy as np
    from app.pipeline.parts import classify

    hsv = np.zeros((400, 300, 3), np.uint8)
    roi = (0, 0, 300, 400)
    solid = np.zeros((400, 300), np.uint8)
    solid[60:380, 40:260] = 1
    ring = solid.copy()
    ring[80:370, 70:230] = 0
    ring[:, :] = ring
    assert classify(solid.astype(bool), roi, hsv, np.empty((0, 2))) == "back_panel"
    assert classify(ring.astype(bool), roi, hsv, np.empty((0, 2))) != "back_panel"


class _Fake:
    """Recogniser stub: answers from a fixed table keyed by prompt set."""

    def __init__(self, wall: float, best: str = "scroll"):
        self.wall, self.best = wall, best

    def classify(self, crop, prompts):
        if "wall" in prompts:
            return {"wall": self.wall, "mandir": 1 - self.wall, "other": 0.0}
        return {k: (0.9 if k == self.best else 0.01) for k in prompts}


def test_a_solid_arch_on_the_wall_is_dropped_but_a_ring_frame_and_real_crown_stay():
    import numpy as np
    from app.pipeline.semantics import drop_wall_parts

    img = np.full((400, 400, 3), 200, np.uint8)
    roi = (0, 0, 400, 400)
    arch = np.zeros((400, 400), bool)
    arch[20:120, 60:340] = True                       # wide, solid, high up
    ring = arch.copy()
    ring[30:110, 70:330] = False                      # frame: big hole
    thin = np.zeros((400, 400), bool)
    thin[20:24, 60:340] = True
    thin[20:120, 60:64] = True
    thin[20:120, 336:340] = True                      # an arc: sparse in its box
    body = [np.zeros((400, 400), bool) for _ in range(2)]
    for m in body:
        m[160:380, 40:360] = True                     # the mandir's own parts, lower down
    n = len(body)
    assert len(drop_wall_parts(img, [arch, *body], roi, _Fake(0.95))[0]) == n
    assert len(drop_wall_parts(img, [arch, *body], roi, _Fake(0.1))[0]) == n + 1           # CLIP says it is the mandir
    assert len(drop_wall_parts(img, [ring, *body], roi, _Fake(0.99))[0]) == n + 1          # a frame is kept even if its crop looks like wall
    assert len(drop_wall_parts(img, [thin, *body], roi, _Fake(0.0))[0]) == n               # a thin arc above the body is never a part
    assert len(drop_wall_parts(img, [arch], roi, None)[0]) == 1                            # no recogniser: nothing dropped


def test_a_valance_or_canopy_frame_inside_the_structure_is_never_taken_for_wall_even_when_clip_says_so():
    """The carved-crown photo: CLIP gave a real lacy valance 0.98 'wall niche' and a thin canopy frame was read as an arc."""
    import numpy as np
    from app.pipeline.semantics import drop_wall_parts

    img = np.full((600, 400, 3), 200, np.uint8)
    roi = (0, 0, 400, 600)
    valance = np.zeros((600, 400), bool)
    valance[180:260, 70:330] = True                    # wide and solid, but BELOW the tops of the crown scrolls and pillars
    frame = np.zeros((600, 400), bool)
    frame[150:420, 30:370] = True
    frame[170:400, 50:350] = False                     # a thin ring: sparse in its box
    others = []
    for x0 in (40, 200):                               # crown scrolls and pillars reach up higher than the valance
        m = np.zeros((600, 400), bool)
        m[40:500, x0:x0 + 150] = True
        others.append(m)
    kept, dropped = drop_wall_parts(img, [valance, frame, *others], roi, _Fake(0.99))
    assert dropped == [] and len(kept) == 4


def test_scroll_and_border_labels_are_assigned_when_the_shape_fits():
    import numpy as np
    from app.pipeline.semantics import refine_labels

    img = np.full((400, 400, 3), 180, np.uint8)
    strip = np.zeros((400, 400), bool)
    strip[300:340, 50:350] = True
    block = np.zeros((400, 400), bool)
    block[100:200, 100:200] = True
    out = refine_labels(img, [strip, block], ["panel", "panel"], (0, 0, 400, 400), _Fake(0.0, best="border"))
    assert out[0] == "border"
    assert refine_labels(img, [block], ["panel"], (0, 0, 400, 400), _Fake(0.0, best="scroll")) == ["scroll"]


def test_grouping_many_overlapping_parts_gives_one_outline_instead_of_a_geometry_error():
    from app.pipeline.regularize import merge_outlines

    def rect(x0, y0, x1, y1):
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    overlapping = [rect(0, 0, 200, 100), rect(150, 20, 400, 120), rect(100, 60, 320, 160), rect(300, 0, 500, 90), rect(10, 10, 490, 150)]
    out = merge_outlines(overlapping, (0, 0, 600, 400))
    assert len(out) >= 4
    xs, ys = [x for x, _ in out], [y for _, y in out]
    assert min(xs) <= 1 and max(xs) >= 499 and max(ys) >= 159
    # bowtie-shaped (self-intersecting) traced outlines used to break the union too
    bow = [(0, 0), (100, 100), (100, 0), (0, 100)]
    assert len(merge_outlines([bow, rect(40, 40, 160, 160)], (0, 0, 600, 400))) >= 3


def test_tall_narrow_panel_that_looks_pierced_becomes_jaali_but_inlay_does_not():
    import numpy as np
    from app.pipeline.semantics import find_jaali_strips

    class Fake:
        """Calls it a jaali when the crop is bright-and-dark striped (std large), else inlay."""
        def classify(self, crop, prompts):
            hot = float(crop.std()) > 40
            return {"jaali": 0.9 if hot else 0.05, "inlay": 0.05 if hot else 0.9, "plain": 0.025, "carving": 0.025}

    img = np.full((400, 200, 3), 200, np.uint8)
    img[:, 20:50:4] = 20                       # striped strip (pierced)
    masks = []
    for x0 in (20, 120):
        m = np.zeros((400, 200), bool)
        m[50:350, x0:x0 + 30] = True
        masks.append(m)
    wide = np.zeros((400, 200), bool); wide[50:150, 60:190] = True
    out = find_jaali_strips(img, masks + [wide], ["panel", "panel", "panel"], Fake())
    assert out == ["jaali_insert", "panel", "panel"]       # the second strip is plain; the wide panel is not a strip
    assert find_jaali_strips(img, masks, ["panel", "panel"], None) == ["panel", "panel"]   # no recogniser: nothing changes
