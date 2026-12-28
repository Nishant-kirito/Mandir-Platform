"""Combining several photos: stitched front shots, a side view for depth, and close-ups for sharper motifs."""
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .calibration import find_subject_bbox
from .vectorize import Path, extract_contours, filter_lattice, hole_like

log = logging.getLogger(__name__)

MIN_GOOD_MATCHES = 12
MIN_INLIERS = 10


class StitchError(Exception):
    pass


def _crop_black_border(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    ys, xs = np.nonzero(gray > 3)
    if not len(xs):
        return image
    return image[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def stitch_front(images: Sequence[np.ndarray]) -> np.ndarray:
    """Join overlapping partial shots of a flat front into one image (SCANS mode suits planar subjects)."""
    if len(images) == 1:
        return images[0]
    stitcher = cv2.Stitcher_create(cv2.Stitcher_SCANS)
    status, pano = stitcher.stitch([cv2.cvtColor(i, cv2.COLOR_RGB2BGR) for i in images])
    if status != cv2.Stitcher_OK:
        reasons = {
            cv2.Stitcher_ERR_NEED_MORE_IMGS: "the photos do not overlap enough (aim for 30–50% overlap)",
            cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "matching features between photos failed",
            cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "camera alignment failed",
        }
        raise StitchError(reasons.get(status, f"stitcher status {status}"))
    return _crop_black_border(cv2.cvtColor(pano, cv2.COLOR_BGR2RGB))


def estimate_depth_mm(side: np.ndarray, height_mm: float) -> Optional[float]:
    """Depth from a side photo: the subject's width/height ratio times the known height (rough, perspective-naive)."""
    x0, y0, x1, y1 = find_subject_bbox(side)
    h, w = side.shape[:2]
    if (x0, y0, x1, y1) == (0, 0, w, h) or y1 - y0 < 10:
        return None
    return round(height_mm * (x1 - x0) / (y1 - y0), 0)


@dataclass
class DetailResult:
    applied: int = 0
    replaced: int = 0
    added: int = 0
    warnings: List[str] = field(default_factory=list)


def _register(detail: np.ndarray, front: np.ndarray) -> Optional[np.ndarray]:
    sift = cv2.SIFT_create(nfeatures=4000)
    kd, dd = sift.detectAndCompute(cv2.cvtColor(detail, cv2.COLOR_RGB2GRAY), None)
    kf, df = sift.detectAndCompute(cv2.cvtColor(front, cv2.COLOR_RGB2GRAY), None)
    if dd is None or df is None or len(kd) < MIN_GOOD_MATCHES or len(kf) < MIN_GOOD_MATCHES:
        return None
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dd, df, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_GOOD_MATCHES:
        return None
    src = np.float32([kd[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kf[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None or inliers is None or int(inliers.sum()) < MIN_INLIERS:
        return None
    h, w = detail.shape[:2]
    corners = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H).reshape(-1, 2)
    fh, fw = front.shape[:2]
    area = cv2.contourArea(corners)
    if not cv2.isContourConvex(corners.astype(np.float32)) or area < 0.002 * fw * fh or area > 0.95 * fw * fh:
        return None
    return H


def apply_details(
    front: np.ndarray, motifs: List[Path], holes: List[bool], details: Sequence[np.ndarray]
) -> Tuple[List[Path], List[bool], DetailResult]:
    """Replace the front's motif contours inside each registered close-up with the close-up's sharper ones."""
    res = DetailResult()
    for i, detail in enumerate(details, start=1):
        H = _register(detail, front)
        if H is None:
            res.warnings.append(f"Detail photo {i} could not be matched to the front photo and was ignored.")
            continue
        h, w = detail.shape[:2]
        region = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H)
        region = region.reshape(-1, 2)

        paths = filter_lattice(extract_contours(detail, (0, 0, w, h)), (0, 0, w, h))
        if not paths:
            res.warnings.append(f"Detail photo {i} was matched but no jaali or carving was found in it.")
            continue
        detail_holes = hole_like(detail, paths)
        mapped = [
            [tuple(map(float, p)) for p in cv2.perspectiveTransform(np.float32(path).reshape(-1, 1, 2), H).reshape(-1, 2)]
            for path in paths
        ]

        keep = [cv2.pointPolygonTest(region, tuple(map(float, np.mean(p, axis=0))), False) < 0 for p in motifs]
        res.replaced += len(motifs) - sum(keep)
        motifs = [p for p, k in zip(motifs, keep) if k] + mapped
        holes = [h_ for h_, k in zip(holes, keep) if k] + detail_holes
        res.added += len(mapped)
        res.applied += 1
    return motifs, holes, res
