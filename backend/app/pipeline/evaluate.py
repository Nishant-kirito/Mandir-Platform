"""Model-free quality metrics for a part detection, so each change to the pipeline can be measured.

All metrics are computed on rasterised part polygons (no photo or ML model needed), which makes them usable on the
stored jobs in output/jobs/*. They measure properties a good decomposition of a mirror-symmetric mandir must have:

- coverage       how much of the silhouette is explained by parts (nothing silently lost)
- overlap        parts should not overlap each other
- panel_share    share of part area left with the generic "panel" label (low = parts were recognised)
- mirror_iou     IoU of the union of parts with its own mirror image about the axis
- pair_score     area-weighted best IoU between each part's mirror image and another part (or itself)
- largest_share  area share of the biggest single part (a very large part is usually a bad merge)
"""
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..schemas import Detection

EVAL_SIDE = 512  # rasterise at this size: metrics are ratios, so resolution barely matters


def _raster(polys: Sequence[Sequence[Tuple[float, float]]], shape: Tuple[int, int], scale: float) -> List[np.ndarray]:
    masks = []
    for poly in polys:
        m = np.zeros(shape, np.uint8)
        pts = np.round(np.array(poly, np.float64) * scale).astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
        masks.append(m.astype(bool))
    return masks


def _mirror(mask: np.ndarray, axis_x: float) -> np.ndarray:
    h, w = mask.shape
    M = np.float32([[-1, 0, 2 * axis_x], [0, 1, 0]])
    return cv2.warpAffine(mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST).astype(bool)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    return inter / max(int(a.sum()) + int(b.sum()) - inter, 1)


def evaluate_detection(detection: Detection, axis_x_px: Optional[float] = None) -> Dict[str, object]:
    """Metrics for one detection. axis_x_px is the symmetry axis in image pixels (default: centre of the silhouette)."""
    scale = min(1.0, EVAL_SIDE / max(detection.image_width, detection.image_height))
    shape = (max(1, round(detection.image_height * scale)), max(1, round(detection.image_width * scale)))
    parts = [p for p in detection.parts if len(p.polygon_px) >= 3]
    masks = _raster([p.polygon_px for p in parts], shape, scale)
    labels = [p.label.value for p in parts]
    areas = np.array([int(m.sum()) for m in masks], np.float64)

    if detection.silhouette_px:
        sil = _raster([detection.silhouette_px], shape, scale)[0]
    else:
        x0, y0, x1, y1 = detection.subject_bbox_px
        sil = np.zeros(shape, bool)
        sil[round(y0 * scale): round(y1 * scale), round(x0 * scale): round(x1 * scale)] = True
    sil_area = max(int(sil.sum()), 1)

    union = np.logical_or.reduce(masks) if masks else np.zeros(shape, bool)
    counts = np.sum(masks, axis=0) if masks else np.zeros(shape, int)
    xs = np.nonzero(sil.any(0))[0]
    axis = axis_x_px * scale if axis_x_px is not None else (float((xs.min() + xs.max()) / 2) if len(xs) else shape[1] / 2)

    total = max(float(areas.sum()), 1.0)
    panel_area = float(sum(a for a, l in zip(areas, labels) if l == "panel"))
    label_counts: Dict[str, int] = {}
    for l in labels:
        label_counts[l] = label_counts.get(l, 0) + 1

    mirrored = [_mirror(m, axis) for m in masks]
    pair = 0.0
    for i, mi in enumerate(mirrored):
        best = max((_iou(mi, masks[j]) for j in range(len(masks)) if masks[j].any()), default=0.0)
        pair += best * areas[i]

    return {
        "parts": len(parts),
        "label_counts": label_counts,
        "coverage": round(float((union & sil).sum()) / sil_area, 3),
        "overlap": round(float((counts > 1).sum()) / max(int(union.sum()), 1), 3),
        "panel_share": round(panel_area / total, 3),
        "mirror_iou": round(_iou(union & sil, _mirror(union & sil, axis)), 3),
        "pair_score": round(pair / total, 3),
        "largest_share": round(float(areas.max()) / sil_area, 3) if len(areas) else 0.0,
    }
