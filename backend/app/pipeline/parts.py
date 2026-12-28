"""Turns raw SAM candidate masks into a de-duplicated, labelled set of mandir parts."""
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .types import BoxPx, PointPx

# Parts with these labels are shown in the editor but not cut.
NON_CUT_LABELS = frozenset({"opening"})

MIN_PART_FRACTION = 0.003   # of subject area
MAX_PART_FRACTION = 0.5
MAX_COVERED_FRACTION = 0.5  # drop a candidate if this much of it is already claimed by smaller parts
CONTAINED_FRACTION = 0.9
SMALL_CONTAINED_FRACTION = 0.02
JAALI_PARTS_MIN_CONTOURS = 15
JAALI_MIN_FILL = 0.5  # lattice bbox / part area; below this the part merely contains a jaali (e.g. a back panel)
SHELF_MIN_ASPECT = 2.5
MIN_INSIDE_FOREGROUND = 0.7   # candidates mostly on the wall/curtains are background, not parts
DUPLICATE_IOU = 0.85
MERGE_MAX_DELTA_E = 10.0      # Lab colour distance below which touching fragments are the same material
MERGE_MAX_DEPTH_DELTA = 0.15  # fragments whose median depth differs more than this (0..1 of the mandir's depth range) are on different planes
MERGE_MIN_SHARED = 0.3        # shared border / smaller fragment's boundary
MERGE_MAX_FRACTION = 0.2      # a merged board stays below this share of the mandir
MERGE_MIN_SOLIDITY = 0.8      # ...and compact (fragments of one board fill their convex hull)
GAP_MIN_FRACTION = 0.015      # uncovered foreground regions this large (of the foreground) become parts
REMAINDER_MIN_SHARE = 0.25    # keep the uncovered rest of a coarse mask if it is at least this share of it
SPLIT_ABOVE_FRACTION = 0.12   # regions larger than this share of the mandir are refined / split at thin necks
QUALITY_SMALL = 0.65          # quality bar for masks of ~1% of the mandir (peacock-sized pieces score ~0.7)...
QUALITY_LARGE = 0.35          # ...relaxing towards this for large structures
QUALITY_SLOPE = 0.3
REFINE_MIN_QUALITY = 0.25
REFINE_MIN_SHARE = 0.02       # sub-parts considered when refining a region, as a share of it
REFINE_MAX_SHARE = 0.6
SPLIT_KERNEL_FRACTION = 0.03  # neck width (of the image's larger side) below which regions are split
RELIEF_MAX_DELTA_E = 12.0     # contained regions closer than this in colour are carving on the container
ORNAMENT_MIN_FRACTION = 0.004
OPENING_BRIGHTER_BY = 0.08    # a lit recess is clearly brighter than the mandir around it
ORNAMENT_MORE_SATURATED = 0.15  # painted/brass figures (peacocks, bells) stand out in colour from the mandir...
BACK_PANEL_MIN_SOLIDITY = 0.4  # a back panel is mostly solid (jaali holes and a carved-out insert allowed); a thin ring around an opening is the frame
ORNAMENT_MAX_SOLIDITY = 0.8     # ...and are irregular, not board-like


def clean_mask(mask: np.ndarray) -> Optional[np.ndarray]:
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def _filled(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, contours, -1, 1, -1)
    return out.astype(bool)


def _as_candidate(c) -> Tuple[np.ndarray, float]:
    return (c, 1.0) if isinstance(c, np.ndarray) else (c[0], float(c[1]))


def _lab_means(image_rgb: np.ndarray, masks: Sequence[np.ndarray]) -> np.ndarray:
    lab = cv2.cvtColor(image_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    return np.array([lab[m].mean(axis=0) if m.any() else np.zeros(3) for m in masks])


def _boundary(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))).astype(bool)


def select_parts(
    candidates: Sequence, roi: BoxPx, image_rgb: Optional[np.ndarray] = None, foreground: Optional[np.ndarray] = None,
    depth: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Foreground-clip, de-duplicate, pick the finest non-overlapping parts, coalesce fragments and fill gaps."""
    items = [_as_candidate(c) for c in candidates]
    if not items:
        return []
    all_items = items
    shape = items[0][0].shape
    have_silhouette = foreground is not None
    if foreground is None:
        x0, y0, x1, y1 = roi
        foreground = np.zeros(shape, bool)
        foreground[y0:y1, x0:x1] = True
    fg_area = max(int(foreground.sum()), 1)

    cleaned: List[Tuple[np.ndarray, float]] = []
    for mask, score in items:
        if score < quality_bar(mask.sum() / fg_area):
            continue
        m = clean_mask(mask)
        if m is None:
            continue
        if (m & foreground).sum() < MIN_INSIDE_FOREGROUND * m.sum():
            continue
        m = clean_mask(m & foreground)
        if m is None:
            continue
        area = int(m.sum())
        if MIN_PART_FRACTION * fg_area <= area <= MAX_PART_FRACTION * fg_area:
            cleaned.append((m, score))

    # Near-duplicates (several grid points hit the same part): keep the best-quality mask.
    cleaned.sort(key=lambda c: -c[1])
    unique: List[np.ndarray] = []
    for m, _ in cleaned:
        area = m.sum()
        if not any((m & u).sum() / (area + u.sum() - (m & u).sum()) > DUPLICATE_IOU for u in unique):
            unique.append(m)

    # Finest parts first; a coarser mask is skipped when smaller parts already explain it.
    unique.sort(key=lambda m: int(m.sum()))
    kept: List[np.ndarray] = []
    claimed = np.zeros(shape, bool)
    for m in unique:
        covered = (m & claimed).sum() / m.sum()
        if covered > MAX_COVERED_FRACTION:
            # A coarse mask largely explained by finer parts: keep what is left of it (the board those parts sit
            # on) when that remainder is itself substantial; otherwise it adds nothing new.
            rest = clean_mask(m & ~claimed)
            if rest is None or rest.sum() < max(REMAINDER_MIN_SHARE * m.sum(), GAP_MIN_FRACTION * fg_area):
                continue
            kept.append(rest)
            claimed |= rest
            continue
        m = m & ~claimed  # parts never overlap
        m = clean_mask(m)
        if m is None or m.sum() < MIN_PART_FRACTION * fg_area:
            continue
        kept.append(m)
        claimed |= m

    if image_rgb is not None:
        kept = coalesce_fragments(kept, image_rgb, fg_area, depth)
    refined: List[np.ndarray] = []
    for m in kept:
        refined += refine_region(m, all_items, fg_area, image_rgb) if m.sum() > SPLIT_ABOVE_FRACTION * fg_area else [m]
    kept = refined
    # Gap filling needs a real silhouette; a bounding box would turn background into parts.
    return kept + (fill_gaps(foreground, kept, fg_area) if have_silhouette else [])


def _solidity(mask: np.ndarray) -> float:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    hull = cv2.convexHull(np.vstack(contours))
    return float(mask.sum()) / max(cv2.contourArea(hull), 1.0)


def normalised_depth(depth: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Depth scaled so the mandir's own 2nd..98th percentile spans 0..1 (larger = closer)."""
    v = depth[region] if region.any() else depth.ravel()
    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
    return (depth - lo) / max(float(hi - lo), 1e-6)


def _solidity_ignoring_small_holes(mask: np.ndarray, max_hole_share: float = 0.05) -> float:
    """Solidity where holes smaller than max_hole_share of the part (a jaali's perforations) count as material, but a
    large hole (the opening a frame surrounds) does not."""
    m = mask.astype(np.uint8)
    contours, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    filled = m.copy()
    limit = max_hole_share * float(m.sum())
    if hierarchy is not None:
        for c, h in zip(contours, hierarchy[0]):
            if h[3] != -1 and cv2.contourArea(c) < limit:
                cv2.drawContours(filled, [c], -1, 1, -1)
    return _solidity(filled.astype(bool))


def coalesce_fragments(
    masks: List[np.ndarray], image_rgb: np.ndarray, fg_area: Optional[int] = None, depth: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Merge fragments of one board, best pair first: same colour, long shared border, and the union must stay a
    compact, reasonably sized piece. (Transitive grouping would chain a whole white-marble mandir into one blob.)

    With `depth`, fragments on different depth planes (a recessed back panel vs. the frame in front of it) are never
    merged, however alike their colour: white marble is the same colour on every plane."""
    masks = list(masks)
    if len(masks) < 2:
        return masks
    total = fg_area or int(np.logical_or.reduce(masks).sum())
    kernel = np.ones((5, 5), np.uint8)
    nd = normalised_depth(depth, np.logical_or.reduce(masks)) if depth is not None else None

    def stats(m: np.ndarray):
        return (
            _lab_means(image_rgb, [m])[0],
            cv2.dilate(m.astype(np.uint8), kernel).astype(bool),
            max(int(_boundary(m).sum()), 1),
            cv2.boundingRect(m.astype(np.uint8)),
            float(np.median(nd[m])) if nd is not None else 0.0,
        )

    info = [stats(m) for m in masks]
    rejected: set = set()
    while True:
        best = None
        for i in range(len(masks)):
            for j in range(i + 1, len(masks)):
                if (id(masks[i]), id(masks[j])) in rejected:
                    continue
                (lab_i, grown_i, bl_i, (xi, yi, wi, hi), d_i), (lab_j, _, bl_j, (xj, yj, wj, hj), d_j) = info[i], info[j]
                if xi > xj + wj + 3 or xj > xi + wi + 3 or yi > yj + hj + 3 or yj > yi + hi + 3:
                    continue
                if np.linalg.norm(lab_i - lab_j) >= MERGE_MAX_DELTA_E:
                    continue
                if abs(d_i - d_j) > MERGE_MAX_DEPTH_DELTA:
                    continue
                ratio = int((grown_i & masks[j]).sum()) / min(bl_i, bl_j)
                if ratio >= MERGE_MIN_SHARED and (best is None or ratio > best[0]):
                    best = (ratio, i, j)
        if best is None:
            return masks
        _, i, j = best
        union = cv2.morphologyEx((masks[i] | masks[j]).astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
        if union.sum() > MERGE_MAX_FRACTION * total or _solidity(union) < MERGE_MIN_SOLIDITY:
            rejected.add((id(masks[i]), id(masks[j])))
            continue
        masks = [m for k, m in enumerate(masks) if k not in (i, j)] + [union]
        info = [x for k, x in enumerate(info) if k not in (i, j)] + [stats(union)]


def quality_bar(area_fraction: float) -> float:
    """Big masks of carved, ornate surfaces score low on stability; a fixed bar would keep only small details."""
    return float(np.clip(QUALITY_SMALL - QUALITY_SLOPE * np.log10(max(area_fraction, 1e-6) / 0.01), QUALITY_LARGE, QUALITY_SMALL))


def refine_region(region: np.ndarray, candidates, fg_area: int, image_rgb: Optional[np.ndarray]) -> List[np.ndarray]:
    """Decompose an oversized region (e.g. pillars + cornice + arch surround) using the finer candidates inside it."""
    area = region.sum()
    inner = []
    for mask, score in candidates:
        if score < REFINE_MIN_QUALITY:
            continue
        a = mask.sum()
        if not (REFINE_MIN_SHARE * area <= a <= REFINE_MAX_SHARE * area):
            continue
        if (mask & region).sum() >= CONTAINED_FRACTION * a:
            inner.append(mask & region)
    inner.sort(key=lambda m: int(m.sum()))
    pieces: List[np.ndarray] = []
    claimed = np.zeros(region.shape, bool)
    for m in inner:
        if (m & claimed).sum() > MAX_COVERED_FRACTION * m.sum():
            continue
        m = clean_mask(m & ~claimed)
        if m is None or m.sum() < MIN_PART_FRACTION * fg_area:
            continue
        pieces.append(m)
        claimed |= m
    rest = region & ~claimed
    rest_pieces = split_at_necks(rest, fg_area) if rest.sum() >= GAP_MIN_FRACTION * fg_area else []
    rest_pieces = [p for p in rest_pieces if p.sum() >= GAP_MIN_FRACTION * fg_area]
    return pieces + rest_pieces if pieces else [region]


def split_at_necks(mask: np.ndarray, fg_area: int) -> List[np.ndarray]:
    """Split an oversized region (e.g. pillars + cornice joined through thin necks) into its bulky pieces."""
    h, w = mask.shape
    k = max(5, int(SPLIT_KERNEL_FRACTION * max(h, w))) | 1
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    seeds = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= GAP_MIN_FRACTION * fg_area]
    if len(seeds) < 2:
        return [mask]
    # Hand every pixel of the region to its nearest bulky piece (necks and edges included).
    markers = np.zeros((h, w), np.int32)
    for idx, i in enumerate(seeds, start=1):
        markers[labels == i] = idx
    _, nearest = cv2.distanceTransformWithLabels(
        (markers == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    seed_of_pixel = np.zeros(nearest.max() + 1, np.int32)
    ys, xs = np.nonzero(markers)
    seed_of_pixel[nearest[ys, xs]] = markers[ys, xs]
    assigned = seed_of_pixel[nearest]
    return [c for c in (clean_mask(mask & (assigned == idx)) for idx in range(1, len(seeds) + 1)) if c is not None]


def fill_gaps(foreground: np.ndarray, kept: Sequence[np.ndarray], fg_area: int) -> List[np.ndarray]:
    """Large parts of the mandir that no candidate explained become parts too, so nothing is silently lost."""
    covered = np.logical_or.reduce(kept) if kept else np.zeros(foreground.shape, bool)
    gaps = cv2.morphologyEx((foreground & ~covered).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(gaps)
    return [
        labels == i for i in range(1, n)
        if GAP_MIN_FRACTION * fg_area <= stats[i, cv2.CC_STAT_AREA] <= MAX_PART_FRACTION * fg_area
    ]


def drop_contained(
    masks: List[np.ndarray], labels: List[str], roi: BoxPx, image_rgb: Optional[np.ndarray] = None,
    fg_area: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[str]]:
    """Handle parts lying inside a larger part.

    Same colour as the container -> relief carving / inlay on that board: dropped (its motif is exported as carving).
    Distinct colour -> a separate decorative piece (peacock, elephant, kalash): kept as an ornament.
    Anything inside a jaali insert is already covered by the jaali vectors and is dropped.
    """
    x0, y0, x1, y1 = roi
    area_ref = fg_area or (x1 - x0) * (y1 - y0)
    small = SMALL_CONTAINED_FRACTION * area_ref
    filled = [_filled(m) for m in masks]
    labs = _lab_means(image_rgb, masks) if image_rgb is not None else None
    keep_masks, keep_labels = [], []
    for i, m in enumerate(masks):
        area = m.sum()
        containers = [
            j for j in range(len(masks))
            if j != i and filled[j].sum() > area and (m & filled[j]).sum() / area >= CONTAINED_FRACTION
        ]
        label = labels[i]
        if containers and label != "jaali_insert":
            container = min(containers, key=lambda j: filled[j].sum())
            if labels[container] == "jaali_insert":
                continue
            distinct = labs is not None and np.linalg.norm(labs[i] - labs[container]) >= RELIEF_MAX_DELTA_E
            if distinct and area >= ORNAMENT_MIN_FRACTION * area_ref:
                label = "ornament"
            elif area < small or not distinct:
                continue
        keep_masks.append(m)
        keep_labels.append(label)
    return keep_masks, keep_labels


def classify(
    mask: np.ndarray, roi: BoxPx, hsv: np.ndarray, jaali_centroids: np.ndarray,
    fg_median_v: float = 0.0, motif_centroids: Optional[np.ndarray] = None, fg_median_s: Optional[float] = None,
) -> str:
    """Heuristic label from position/shape within the subject and brightness; users correct it in the editor."""
    x0, y0, x1, y1 = roi
    W, H = max(x1 - x0, 1), max(y1 - y0, 1)
    ys, xs = np.nonzero(mask)
    w_px, h_px = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    w, h = w_px / W, h_px / H
    top, cy = (ys.min() - y0) / H, ((ys.min() + ys.max()) / 2 - y0) / H

    if len(jaali_centroids):
        filled = _filled(mask)
        cx_i = np.clip(jaali_centroids[:, 0].astype(int), 0, mask.shape[1] - 1)
        cy_i = np.clip(jaali_centroids[:, 1].astype(int), 0, mask.shape[0] - 1)
        inside = jaali_centroids[filled[cy_i, cx_i]]
        if len(inside) >= JAALI_PARTS_MIN_CONTOURS:
            # Robust extent: one stray contour must not stretch the lattice over a whole back panel.
            span = np.percentile(inside, 95, axis=0) - np.percentile(inside, 5, axis=0)
            if span[0] * span[1] / filled.sum() >= JAALI_MIN_FILL:
                return "jaali_insert"
    if fg_median_s is not None:
        sat = hsv[..., 1][mask].mean() / 255
        bbox_fill = mask.sum() / max(w_px * h_px, 1)
        if sat >= fg_median_s + ORNAMENT_MORE_SATURATED and _solidity(mask) < ORNAMENT_MAX_SOLIDITY and bbox_fill < 0.75:
            return "ornament"
    if top < 0.06 and w > 0.7:
        return "crown"
    if h > 0.45 and h_px / w_px >= 4:
        return "pillar"
    if w_px / h_px >= SHELF_MIN_ASPECT and h < 0.07:
        return "counter_top" if cy > 0.75 else "shelf"
    if cy > 0.82 and h > 0.08:
        return "drawer_front"
    if h > 0.3 and w > 0.2 and _solidity_ignoring_small_holes(mask) >= BACK_PANEL_MIN_SOLIDITY:
        return "back_panel"
    v = hsv[..., 2][mask].mean() / 255
    s = hsv[..., 1][mask].mean() / 255
    has_motifs = False
    if motif_centroids is not None and len(motif_centroids):
        ci = np.clip(motif_centroids.astype(int), 0, [mask.shape[1] - 1, mask.shape[0] - 1])
        has_motifs = int(mask[ci[:, 1], ci[:, 0]].sum()) >= 3
    # A lit recess: bright, plain and clearly brighter than the mandir itself (white marble is bright everywhere).
    if v > 0.7 and s < 0.35 and not has_motifs and v >= fg_median_v + OPENING_BRIGHTER_BY:
        return "opening"
    return "panel"


def mask_to_polygon(mask: np.ndarray, epsilon_px: float = 0.7, max_points: int = 1500) -> List[PointPx]:
    """Dense outline (sub-pixel-ish detail kept) so curves and ornaments can be fitted faithfully later."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    eps = epsilon_px
    approx = cv2.approxPolyDP(largest, eps, True)
    while len(approx) > max_points:
        eps *= 1.5
        approx = cv2.approxPolyDP(largest, eps, True)
    return [(int(p[0][0]), int(p[0][1])) for p in approx] if len(approx) >= 3 else []
