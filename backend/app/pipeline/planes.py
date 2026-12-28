"""Flatten boards seen at an angle (open doors, side walls in 3/4 views) into true front-on drawings."""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]


@dataclass
class BoardQuad:
    corners: List[Point]  # TL, TR, BR, BL in image pixels
    near_edge: str        # "left" | "right": the vertical edge nearer the camera (free edge of an open door)


def _order(pts: np.ndarray) -> np.ndarray:
    """TL, TR, BR, BL."""
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def fit_quad(mask: np.ndarray) -> Optional[np.ndarray]:
    """Quadrilateral of a planar board seen in perspective: two near-vertical sides, slanted top and bottom.

    Vertical sides come from robust left/right column extents; top and bottom are lines fitted to the region's
    upper and lower boundary (they converge towards the vanishing point)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return None
    x_l, x_r = np.percentile(xs, 1), np.percentile(xs, 99)
    if x_r - x_l < 4:
        return None
    cols = np.arange(int(x_l), int(x_r) + 1)
    tops, bots, used = [], [], []
    for c in cols:
        col = np.nonzero(mask[:, c])[0]
        if len(col) < 5:
            continue
        tops.append(col.min())
        bots.append(col.max())
        used.append(c)
    if len(used) < 4:
        return None
    used = np.array(used, float)

    def robust_line(y):
        y = np.array(y, float)
        a, b = np.polyfit(used, y, 1)
        res = np.abs(y - (a * used + b))
        keep = res <= max(np.percentile(res, 70), 1.5)
        return np.polyfit(used[keep], y[keep], 1)

    ta, tb = robust_line(tops)
    ba, bb = robust_line(bots)
    quad = np.array([[x_l, ta * x_l + tb], [x_r, ta * x_r + tb], [x_r, ba * x_r + bb], [x_l, ba * x_l + bb]], np.float32)
    return _order(quad)


def board_quad(mask: np.ndarray, depth: Optional[np.ndarray]) -> Optional[BoardQuad]:
    quad = fit_quad(mask)
    if quad is None:
        return None
    near = "left"
    if depth is not None:
        ys, xs = np.nonzero(mask)
        mid = np.median(xs)
        left, right = depth[mask & (np.arange(mask.shape[1])[None, :] < mid)], depth[mask & (np.arange(mask.shape[1])[None, :] >= mid)]
        if len(left) and len(right):
            near = "left" if np.median(left) > np.median(right) else "right"
    return BoardQuad([tuple(map(float, p)) for p in quad], near)


def true_width_mm(quad: BoardQuad, mm_per_px: float, depth_span_mm: float) -> float:
    """Board width from its projected width and how much deeper its far edge is (Pythagoras in plan view)."""
    tl, tr, br, bl = np.array(quad.corners)
    projected = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2 * mm_per_px
    return float(np.hypot(projected, depth_span_mm))


def rectify(image_rgb: np.ndarray, quad: BoardQuad, width_mm: float, height_mm: float, px_per_mm: float = 1.0) -> np.ndarray:
    """Warp the board to a flat, front-on image of width_mm × height_mm (at px_per_mm)."""
    w, h = max(int(round(width_mm * px_per_mm)), 2), max(int(round(height_mm * px_per_mm)), 2)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    H = cv2.getPerspectiveTransform(np.array(quad.corners, np.float32), dst)
    return cv2.warpPerspective(image_rgb, H, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def homography(quad: BoardQuad, width_mm: float, height_mm: float) -> np.ndarray:
    """Image px -> board mm (origin top-left of the flat board, y down)."""
    dst = np.array([[0, 0], [width_mm, 0], [width_mm, height_mm], [0, height_mm]], np.float32)
    return cv2.getPerspectiveTransform(np.array(quad.corners, np.float32), dst)
