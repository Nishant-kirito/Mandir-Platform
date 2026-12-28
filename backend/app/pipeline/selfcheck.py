"""How trustworthy is a parse? Cheap numbers computed from a Detection, with no ground truth.

- coverage:   share of the mandir silhouette covered by parts
- generic:    share of covered area labelled just "panel" (the parser could not say what it is)
- symmetry:   mirror IoU of all parts about the vertical axis (a mandir is left/right symmetric)
- by_label:   part count per label

`warnings` turn these into short messages for the editor."""
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List

import cv2
import numpy as np

from ..schemas import Detection

MIN_COVERAGE = 0.6
MAX_GENERIC = 0.5
MIN_SYMMETRY = 0.8


@dataclass
class ParseQuality:
    coverage: float
    generic: float
    symmetry: float
    by_label: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def _raster(detection: Detection, step: int = 4):
    w, h = detection.image_width // step, detection.image_height // step
    area = np.zeros((h, w), np.uint8)
    generic = np.zeros((h, w), np.uint8)
    for p in detection.parts:
        pts = np.round(np.array(p.polygon_px) / step).astype(np.int32)
        cv2.fillPoly(area, [pts], 1)
        if p.label.value == "panel":
            cv2.fillPoly(generic, [pts], 1)
    sil = np.zeros_like(area)
    if detection.silhouette_px:
        cv2.fillPoly(sil, [np.round(np.array(detection.silhouette_px) / step).astype(np.int32)], 1)
    else:
        x0, y0, x1, y1 = (v // step for v in detection.subject_bbox_px)
        sil[y0:y1, x0:x1] = 1
    return area.astype(bool), generic.astype(bool), sil.astype(bool)


AXIS_SEARCH = 0.10   # the symmetry axis is searched this far (of the width) either side of the silhouette's centre


def _best_symmetry(area: np.ndarray, sil: np.ndarray) -> float:
    """Mirror IoU of the parts about the best vertical axis near the silhouette's centre (a lamp beside the mandir
    skews the silhouette's own centre, so a small search is allowed)."""
    w = area.shape[1]
    xs = np.nonzero(sil.any(axis=0))[0]
    centre = (xs.min() + xs.max()) / 2 if len(xs) else w / 2
    cols = np.arange(w)
    best = 0.0
    for cx in np.arange(centre - AXIS_SEARCH * w, centre + AXIS_SEARCH * w + 0.5, 0.5):
        src = np.round(2 * cx - cols).astype(int)
        ok = (src >= 0) & (src < w)
        flipped = np.zeros_like(area)
        flipped[:, cols[ok]] = area[:, src[ok]]
        union = (area | flipped).sum()
        if union:
            best = max(best, float((area & flipped).sum() / union))
    return best


def assess(detection: Detection) -> ParseQuality:
    area, generic, sil = _raster(detection)
    sil_area = max(int(sil.sum()), 1)
    covered = area & sil
    coverage = covered.sum() / sil_area
    gen = (generic & sil).sum() / max(int(covered.sum()), 1)
    symmetry = _best_symmetry(area, sil)
    q = ParseQuality(float(coverage), float(gen), symmetry, dict(Counter(p.label.value for p in detection.parts)))
    if q.coverage < MIN_COVERAGE:
        q.warnings.append(f"Only {q.coverage:.0%} of the mandir was split into parts; check for missing areas.")
    if q.generic > MAX_GENERIC:
        q.warnings.append(f"{q.generic:.0%} of the parts are unlabelled panels; check their labels.")
    if q.symmetry < MIN_SYMMETRY:
        q.warnings.append(f"Parts are only {q.symmetry:.0%} left/right symmetric; one side may be merged or missing.")
    return q
