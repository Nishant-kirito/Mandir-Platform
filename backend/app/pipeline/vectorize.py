from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .types import BoxPx

Path = List[Tuple[float, float]]

LATTICE_RADIUS_FRACTION = 0.08   # of subject width
LATTICE_MIN_NEIGHBOURS = 4
LATTICE_CONCENTRIC_FRACTION = 0.01  # centroids closer than this are the same feature (inner/outer edge)
LATTICE_MAX_AREA_FRACTION = 0.01  # of subject area; larger contours are part edges, not lattice holes


def extract_contours(image_rgb: np.ndarray, roi: BoxPx, min_area_px: float = 50.0) -> List[Path]:
    """Closed contours of carved/lit detail inside the region of interest, in full-image pixel coordinates."""
    x0, y0, x1, y1 = roi
    crop = cv2.cvtColor(image_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    if crop.size == 0:
        return []
    blurred = cv2.GaussianBlur(crop, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4)
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_TC89_L1)

    paths = []
    for cnt in contours:
        if cv2.contourArea(cnt) <= min_area_px:
            continue
        approx = cv2.approxPolyDP(cnt, 0.005 * cv2.arcLength(cnt, True), True)
        if len(approx) >= 3:
            paths.append([(float(p[0][0] + x0), float(p[0][1] + y0)) for p in approx])
    return paths


def filter_lattice(paths: List[Path], roi: BoxPx) -> List[Path]:
    """Keep only contours that belong to a dense cluster (jaali), dropping isolated handles, lamps and part edges."""
    if not paths:
        return []
    x0, y0, x1, y1 = roi
    width, area = max(x1 - x0, 1), max((x1 - x0) * (y1 - y0), 1)
    arrays = [np.asarray(p, np.float32) for p in paths]
    centroids = np.array([a.mean(axis=0) for a in arrays])
    areas = np.array([cv2.contourArea(a) for a in arrays])
    dist = np.linalg.norm(centroids[:, None] - centroids[None], axis=2)
    small = areas < LATTICE_MAX_AREA_FRACTION * area
    # Concentric contours (inner/outer edges of one handle or hole) must not count as each other's neighbours.
    near = (dist < LATTICE_RADIUS_FRACTION * width) & (dist > LATTICE_CONCENTRIC_FRACTION * width) & small[None, :]
    # DBSCAN-style: dense "core" contours define the lattice; contours next to a core (e.g. corner holes) join it.
    core = small & (near.sum(axis=1) >= LATTICE_MIN_NEIGHBOURS)
    keep = small & (core | (near & core[None, :]).any(axis=1))
    return [p for p, k in zip(paths, keep) if k]


def centroids(paths: List[Path]) -> np.ndarray:
    return np.array([np.mean(p, axis=0) for p in paths]) if paths else np.zeros((0, 2))


# Cut-through jaali shows light (backlit) or shadow through the hole; inlay/carving is mid-tone and coloured.
HOLE_BRIGHT_V = 0.75
HOLE_DARK_V = 0.2
HOLE_MAX_S = 0.3


def hole_like(image_rgb: np.ndarray, paths: List[Path]) -> List[bool]:
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    out = []
    for p in paths:
        mask = np.zeros(image_rgb.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.asarray(p, np.int32)], 1)
        sel = mask.astype(bool)
        if sel.sum() < 3:
            out.append(False)
            continue
        s = hsv[..., 1][sel].mean() / 255
        v = hsv[..., 2][sel].mean() / 255
        out.append(bool((v >= HOLE_BRIGHT_V and s <= HOLE_MAX_S) or v <= HOLE_DARK_V))
    return out


INLAY_MIN_DELTA_E = 10.0         # a pixel this far from the board's colour (Lab) belongs to the inlay / carving / lit pattern
INLAY_MAX_DELTA_E = 40.0
INLAY_MIN_COVER = 0.004          # share of the board the pattern covers; less is noise, more means the board colour was misjudged
INLAY_MAX_COVER = 0.6
INLAY_BLOB_FRACTION = 1.5e-4     # pockets smaller than this share of the board are speckle
INLAY_LOCAL_FRACTION = 0.5       # ...and differ from the board's local surroundings by at least this share of that threshold
INLAY_EDGE_FRACTION = 0.03       # keep this far (of the board's short side) from its edge: board edges are not pattern

PocketPx = Tuple[Path, List[Path]]  # (outline, interior islands) in image pixels


def board_pockets(image_rgb: np.ndarray, board: np.ndarray) -> List[PocketPx]:
    """The pattern on one board as filled areas: wherever the surface differs in colour from the board itself.

    Edge detection traces both sides of every stroke, which reads as scribbles. A CNC pockets (and resin fills) the
    *area* of a petal or a vine, and a backlit jaali is cut as the lit area, so the pattern is extracted as areas:
    pixels whose Lab colour is far from the board's median colour (Otsu-thresholded, so it adapts to faint and strong
    patterns alike), cleaned of speckle. Interior islands (an Om's counters, the eye of a petal) are kept."""
    ys, xs = np.nonzero(board)
    if len(xs) < 400:
        return []
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    k = max(3, int(INLAY_EDGE_FRACTION * min(x1 - x0, y1 - y0))) | 1
    region = cv2.erode(board[y0:y1, x0:x1].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    area = int(region.sum())
    if area < 300:
        return []
    lab = cv2.cvtColor(image_rgb[y0:y1, x0:x1].astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    delta = np.linalg.norm(lab - np.median(lab[region], axis=0), axis=2)
    otsu, _ = cv2.threshold(np.clip(delta[region] * 255 / 60, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = float(np.clip(otsu * 60 / 255, INLAY_MIN_DELTA_E, INLAY_MAX_DELTA_E))
    # Smooth lighting (a gradient across a lit board, a shadow) differs from the board's median colour but not from its
    # surroundings: require local contrast too, measured against a blurred copy of the board itself.
    sigma = max(6.0, 0.1 * min(x1 - x0, y1 - y0))
    weight = cv2.GaussianBlur(region.astype(np.float32), (0, 0), sigma)
    local = np.stack([cv2.GaussianBlur(lab[..., c] * region, (0, 0), sigma) for c in range(3)], axis=2) / np.maximum(weight[..., None], 1e-3)
    contrast = np.linalg.norm(lab - local, axis=2)
    pattern = ((delta > t) & (contrast > INLAY_LOCAL_FRACTION * t) & region).astype(np.uint8) * 255
    pattern = cv2.morphologyEx(cv2.medianBlur(pattern, 3), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if not INLAY_MIN_COVER <= int((pattern > 0).sum()) / area <= INLAY_MAX_COVER:
        return []
    contours, hierarchy = cv2.findContours(pattern, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    min_area = max(12.0, INLAY_BLOB_FRACTION * area)

    def path(cnt) -> Path:
        approx = cv2.approxPolyDP(cnt, 0.7, True)
        return [(float(p[0][0] + x0), float(p[0][1] + y0)) for p in approx]

    out: List[PocketPx] = []
    for i, cnt in enumerate(contours):
        if hierarchy[0][i][3] != -1 or cv2.contourArea(cnt) < min_area:  # holes are attached to their outline below
            continue
        holes = [path(c) for j, c in enumerate(contours) if hierarchy[0][j][3] == i and cv2.contourArea(c) >= min_area * 0.5]
        shell = path(cnt)
        if len(shell) >= 3:
            out.append((shell, [h for h in holes if len(h) >= 3]))
    return out
