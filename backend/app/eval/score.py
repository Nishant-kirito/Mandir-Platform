"""Render-compare scoring: how closely does the design match the photo it came from, and what did it throw away?

The design is rendered back onto the photo's frame (millimetres to pixels, the inverse of how it was fitted) and compared
with the photo's own silhouette, band by band from the crown down. Every traced part is also checked: is it under a board
of the design, or was it lost between the trace and the render? That second number is the one that found most of this
project's bugs (a crown with no room, a jaali that never reached the design), so it is reported as plainly as the first.

No ground truth is needed: the photo is the reference. It cannot say a pattern is the *right* pattern, only that something
is there where the photo has something."""
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely.geometry import Polygon

from ..design.template import Component, Design
from ..pipeline.calibration import PixelToMM
from ..schemas import Detection, ScoreBand, ScoreReport, UnusedPart

BANDS = ("crown & canopy (top quarter)", "upper body", "lower body", "base & drawers")
EDGE_TOL_PX = 4           # a design line within this many pixels of a photo edge matches it (the photo is ~1000 px: a few mm)
PLAIN_EDGE_PX = 40        # a part with fewer photo-edge pixels than this is plain: covering it is enough
DETAIL_USED_MIN = 0.3     # an ornate part counts as used only if this much of its edges has a design line beside it
USED_MIN_COVER = 0.5      # a traced part counts as used when at least this much of it lies under the design
MIN_PART_PX = 150         # smaller traced shapes are specks, not parts
PRESENT_ROLES = ("pillar", "mullion", "addon")   # drawn but not cut: they are still in the photo, so they are in the render


def _fill(shape: Sequence[Tuple[float, float]], hw: Tuple[int, int]) -> np.ndarray:
    m = np.zeros(hw, np.uint8)
    cv2.fillPoly(m, [np.round(np.array(shape)).astype(np.int32)], 1)
    return m.astype(bool)


def render_design(design: Design, cal: PixelToMM, hw: Tuple[int, int]) -> np.ndarray:
    """Everything the design puts on the front elevation, as a photo-sized mask (through-cuts count as present: the photo's
    own silhouette includes what is seen through a jaali)."""
    out = np.zeros(hw, bool)
    for c in design.components:
        if c.view != "front" or c.role == "reference":
            continue
        if c.cut or c.role in PRESENT_ROLES:
            for poly in ([c.outline] if isinstance(c.outline, Polygon) else list(c.outline.geoms)):
                out |= _fill([cal.to_px(x, y) for x, y in poly.exterior.coords], hw)
    return out


def design_lines(design: Design, cal: PixelToMM, hw: Tuple[int, int]) -> np.ndarray:
    """Every cut and carve line of the design (outlines, through-cuts, carving pockets) drawn 1 px wide at photo scale."""
    out = np.zeros(hw, np.uint8)
    for c in design.components:
        if c.view != "front" or c.role == "reference" or not (c.cut or c.role in PRESENT_ROLES):
            continue
        for g in [c.outline, *c.holes, *c.carving]:
            for poly in ([g] if isinstance(g, Polygon) else list(getattr(g, "geoms", []))):
                for ring in [poly.exterior, *poly.interiors]:
                    cv2.polylines(out, [np.round(np.array([cal.to_px(x, y) for x, y in ring.coords])).astype(np.int32)], True, 1, 1)
    return out.astype(bool)


def photo_edges(image: np.ndarray, region: np.ndarray, trim: bool = True) -> np.ndarray:
    """The photo's edges inside the mandir (Canny with thresholds from the image's own median, so it adapts to faint carving)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (0, 0), 1.2)
    med = float(np.median(gray[region])) if region.any() else 128.0
    edges = cv2.Canny(gray, int(max(10, 0.5 * med * 0.4)), int(max(30, med * 0.5))) > 0
    if not trim:
        return edges & cv2.dilate(region.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return edges & cv2.erode(region.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


def _near(lines: np.ndarray, tol: int = EDGE_TOL_PX) -> np.ndarray:
    """Pixels within tol of a line."""
    if not lines.any():
        return np.zeros_like(lines)
    return cv2.distanceTransform((~lines).astype(np.uint8), cv2.DIST_L2, 3) <= tol


def _frame_box(frame_px: Tuple[float, float, float, float], hw: Tuple[int, int]) -> np.ndarray:
    h, w = hw
    x0, y0, x1, y1 = (int(round(v)) for v in frame_px)
    box = np.zeros(hw, bool)
    box[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)] = True
    return box


def score(design: Design, detection: Detection, frame_px: Tuple[float, float, float, float],
          image: Optional[np.ndarray] = None) -> Tuple[ScoreReport, np.ndarray]:
    """(report, an overlay image showing the design, the unused parts and the ignored shapes over the photo's frame)."""
    hw = (detection.image_height, detection.image_width)
    p = design.params
    cal = PixelToMM(tuple(frame_px), p.width_mm, p.height_mm)
    box = _frame_box(frame_px, hw)
    sil = _fill(detection.silhouette_px, hw) & box if detection.silhouette_px else box
    ren = render_design(design, cal, hw) & box

    inter, union = int((sil & ren).sum()), int((sil | ren).sum())
    iou = inter / union if union else 0.0
    sil_area = max(int(sil.sum()), 1)
    missing, extra = int((sil & ~ren).sum()) / sil_area, int((ren & ~sil).sum()) / sil_area

    have_detail = image is not None
    lines = design_lines(design, cal, hw) & box if have_detail else None
    pedges = photo_edges(image, sil) if have_detail else None
    if have_detail:
        never_cut = np.zeros(hw, bool)   # pillars are never cut (workshop rule): their carving is not detail the design is missing
        for c in design.components:
            if c.view == "front" and (c.role == "pillar" or any(q.startswith("stamp:") for q in c.provenance)):
                # (composed boards too: their pattern is a clean library vine, judged by being there, not by lying on the photo's edges)
                never_cut |= _fill([cal.to_px(x, y) for x, y in c.outline.exterior.coords], hw)
        skip = cv2.dilate(never_cut.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        pedges = pedges & ~skip
        lines = lines & ~skip
    near_design = _near(lines) if have_detail else None
    near_photo = _near(photo_edges(image, sil, trim=False)) if have_detail else None   # boundary edges count when judging the design's lines
    x0, y0, x1, y1 = (int(round(v)) for v in frame_px)
    edges = np.linspace(y0, y1, 5).astype(int)
    bands = []
    for name, ya, yb in zip(BANDS, edges[:-1], edges[1:]):
        band = np.zeros(hw, bool)
        band[max(ya, 0):max(yb, 0), :] = True
        s, r = sil & band, ren & band
        u = int((s | r).sum())
        d_rec = 1.0
        if have_detail and (pedges & band).sum() >= PLAIN_EDGE_PX:
            d_rec = float((near_design & pedges & band).sum() / (pedges & band).sum())
        bands.append(ScoreBand(name=name, iou=round(int((s & r).sum()) / u, 3) if u else 1.0,
                               missing=round(int((s & ~r).sum()) / max(int(s.sum()), 1), 3), detail_recall=round(d_rec, 3)))
    detail_recall = float((near_design & pedges).sum() / max(int(pedges.sum()), 1)) if have_detail else 1.0
    detail_precision = float((near_photo & lines).sum() / max(int(lines.sum()), 1)) if have_detail else 1.0

    unused: List[UnusedPart] = []
    total_area = used_area = 0.0
    counted = 0
    for part in detection.parts:
        if part.label.value == "opening":
            continue                                   # niches and lit recesses are reference, not boards
        m = _fill(part.polygon_px, hw)
        area = int(m.sum())
        if area < MIN_PART_PX:
            continue
        counted += 1
        covered = int((m & ren).sum()) / area
        total_area += area
        ornate_ok = True
        if have_detail and (pedges & m).sum() >= PLAIN_EDGE_PX:   # an ornate part needs design lines in it, not just a board under it
            ornate_ok = float((near_design & pedges & m).sum() / (pedges & m).sum()) >= DETAIL_USED_MIN
        if covered >= USED_MIN_COVER and ornate_ok:
            used_area += area
        else:
            ys, xs = np.nonzero(m)
            unused.append(UnusedPart(id=part.id, label=part.label.value, bbox_px=(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                                     covered=round(covered, 3)))
    recall = used_area / total_area if total_area else 1.0
    ignored = dict(Counter(ig.reason for ig in detection.ignored))

    report = ScoreReport(silhouette_iou=round(iou, 3), missing_share=round(missing, 3), extra_share=round(extra, 3), bands=bands,
                         detail_recall=round(detail_recall, 3), detail_precision=round(detail_precision, 3),
                         part_recall=round(recall, 3), parts_total=counted, unused_parts=unused, ignored=ignored)
    report.summary = _summary(report)
    return report, _overlay(design, detection, cal, hw, ren, unused, box, image)


def _summary(r: ScoreReport) -> List[str]:
    out = []
    worst = min(r.bands, key=lambda b: b.iou)
    if r.silhouette_iou < 0.85:
        out.append(f"The design covers only {r.silhouette_iou:.0%} of the photo's outline; weakest in the {worst.name} ({worst.iou:.0%}).")
    if r.missing_share > 0.1:
        out.append(f"{r.missing_share:.0%} of the photo's outline has nothing in the design.")
    if r.extra_share > 0.1:
        out.append(f"{r.extra_share:.0%} of the design sits where the photo shows nothing.")
    thin = [b for b in r.bands if b.detail_recall < 0.35]
    if thin:
        out.append("Little of the photo's detail reached the design in: " + ", ".join(f"{b.name} ({b.detail_recall:.0%})" for b in thin) + ".")
    if r.part_recall < 0.8 and r.unused_parts:
        labels = Counter(u.label for u in r.unused_parts)
        out.append(f"Only {r.part_recall:.0%} of the traced parts reached the design; unused: " + ", ".join(f"{n} {k}" for k, n in labels.most_common(5)) + ".")
    return out or ["The design matches the photo's outline and uses the traced parts."]


def _overlay(design: Design, detection: Detection, cal: PixelToMM, hw: Tuple[int, int], ren: np.ndarray,
             unused: Sequence[UnusedPart], box: np.ndarray, image: Optional[np.ndarray] = None) -> np.ndarray:
    base = np.full((*hw, 3), 235, np.uint8) if image is None else image.copy()
    out = (base * 0.55 + 255 * 0.45).astype(np.uint8)
    tint = np.zeros_like(out)
    tint[ren] = (40, 160, 80)
    out = np.where(ren[..., None], (out * 0.6 + tint * 0.4).astype(np.uint8), out)
    cnts, _ = cv2.findContours(ren.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (20, 110, 50), 2)
    for ig in detection.ignored:
        cv2.polylines(out, [np.round(np.array(ig.polygon_px)).astype(np.int32)], True, (110, 110, 110), 2, cv2.LINE_AA)
    by_id = {p.id: p for p in detection.parts}
    for u in unused:
        pts = np.round(np.array(by_id[u.id].polygon_px)).astype(np.int32)
        cv2.polylines(out, [pts], True, (220, 30, 30), 3, cv2.LINE_AA)
    return out
