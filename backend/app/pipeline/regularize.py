"""Turns noisy traced outlines into the clean shapes furniture is actually made of."""
from typing import Dict, Iterable, List, Literal, Sequence, Tuple

import cv2
import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.ops import unary_union, split
from shapely.validation import make_valid

from .curves import fit_curved

Point = Tuple[float, float]
FittedShape = Literal["rectangle", "ellipse", "freeform", "curved"]

RECT_MIN_IOU = 0.86
ELLIPSE_MIN_IOU = 0.9
# Labels that are physically rectangular boards: perspective in the photo makes them look tapered, so accept looser fits.
RECT_LABELS = frozenset({"pillar", "shelf", "counter_top", "drawer_front", "back_panel", "panel", "opening"})
RECT_LABEL_MIN_IOU = 0.7
TRUE_RECT_MIN_IOU = 0.93       # anything this rectangular is a rectangle whatever its label
CURVED_MIN_FRACTION = 0.3      # outlines with more curved perimeter than this may keep their curves
CURVE_MIN_GAIN = 0.02          # ...but only if curves explain the trace clearly better than straight edges
ELLIPSE_STRICT_MIN_IOU = 0.95
ROUND_LABELS = frozenset({"jaali_insert"})
ROUND_LABEL_MIN_IOU = 0.82
CIRCLE_ASPECT_TOLERANCE = 0.06
AXIS_SNAP_DEGREES = 8.0
ELLIPSE_SEGMENTS = 96
SPUR_FRACTION = 0.12  # opening radius relative to the part's short side, removes thin protrusions


def _valid(points: Sequence[Point]) -> Polygon | None:
    if len(points) < 3:
        return None
    geom = make_valid(Polygon(points))
    if geom.is_empty or geom.area == 0:
        geom = Polygon(points).buffer(0)
    polys = [g for g in _flatten(geom) if g.area > 0]
    return max(polys, key=lambda p: p.area) if polys else None


def _flatten(geom) -> List[Polygon]:
    """All polygons in a geometry, however deeply nested (make_valid can return collections of multipolygons)."""
    if isinstance(geom, Polygon):
        return [geom]
    return [p for g in getattr(geom, "geoms", []) for p in _flatten(g)]


def _iou(a: Polygon, b: Polygon) -> float:
    union = a.union(b).area
    return a.intersection(b).area / union if union else 0.0


def _despur(poly: Polygon) -> Polygon:
    """Morphological opening: strips thin slivers that SAM leaks along shadows and adjacent parts."""
    minx, miny, maxx, maxy = poly.bounds
    k = max(1.0, SPUR_FRACTION * min(maxx - minx, maxy - miny))
    opened = poly.buffer(-k, join_style=1).buffer(k, join_style=1)
    if isinstance(opened, MultiPolygon):
        opened = max(opened.geoms, key=lambda p: p.area)
    return opened if isinstance(opened, Polygon) and opened.area > 0.5 * poly.area else poly


def fit_rectangle(poly: Polygon) -> Polygon:
    core = _despur(poly)
    return box(*core.bounds)


def fit_ellipse(poly: Polygon) -> Polygon | None:
    pts = np.asarray(poly.exterior.coords, np.float32)
    if len(pts) < 5:
        return None
    (cx, cy), (w, h), angle = cv2.fitEllipse(pts)
    if w <= 0 or h <= 0:
        return None
    if abs(w - h) / max(w, h) <= CIRCLE_ASPECT_TOLERANCE:
        w = h = (w + h) / 2
        angle = 0.0
    t = np.linspace(0, 2 * np.pi, ELLIPSE_SEGMENTS, endpoint=False)
    a, b, th = w / 2, h / 2, np.deg2rad(angle)
    xs = cx + a * np.cos(t) * np.cos(th) - b * np.sin(t) * np.sin(th)
    ys = cy + a * np.cos(t) * np.sin(th) + b * np.sin(t) * np.cos(th)
    return Polygon(list(zip(xs, ys)))


def fit_freeform(poly: Polygon) -> Polygon:
    """Few straight edges; near-horizontal/vertical edges snapped exactly to the axes."""
    core = _despur(poly)
    pts = np.asarray(core.exterior.coords[:-1], np.float32).reshape(-1, 1, 2)
    approx = cv2.approxPolyDP(pts, 0.015 * cv2.arcLength(pts, True), True).reshape(-1, 2).astype(float)
    if len(approx) < 3:
        return core
    n = len(approx)
    for horizontal in (True, False):
        for i in range(n):
            p, q = approx[i], approx[(i + 1) % n]
            dx, dy = q[0] - p[0], q[1] - p[1]
            ang = np.degrees(np.arctan2(abs(dy), abs(dx)))
            if horizontal and ang <= AXIS_SNAP_DEGREES:
                p[1] = q[1] = (p[1] + q[1]) / 2
            elif not horizontal and ang >= 90 - AXIS_SNAP_DEGREES:
                p[0] = q[0] = (p[0] + q[0]) / 2
    return _valid([tuple(p) for p in approx]) or core


def _is_axis_rect(poly: Polygon) -> bool:
    return len(poly.exterior.coords) == 5 and abs(poly.area - box(*poly.bounds).area) < 1e-6 * max(poly.area, 1)


def fit_curved_polygon(poly: Polygon) -> Tuple[Polygon | None, float]:
    outline, fraction = fit_curved(list(poly.exterior.coords)[:-1])
    return _valid(outline), fraction


def regularize(points: Sequence[Point], shape: str = "auto", label: str = "") -> Tuple[Polygon | None, FittedShape]:
    """Fit the requested shape, or for 'auto' the simplest shape that explains the traced outline (biased by label)."""
    poly = _valid(points)
    if poly is None:
        return None, "freeform"
    if shape == "custom":  # hand-adjusted outline: used exactly as drawn
        return poly, ("rectangle" if _is_axis_rect(poly) else "freeform")
    if shape == "rectangle":
        return fit_rectangle(poly), "rectangle"
    if shape == "ellipse":
        ell = fit_ellipse(poly)
        return (ell, "ellipse") if ell is not None else (fit_freeform(poly), "freeform")
    if shape == "freeform":
        return fit_freeform(poly), "freeform"
    if shape == "curved":
        return fit_curved_polygon(poly)[0], "curved"

    rect, ell = fit_rectangle(poly), fit_ellipse(poly)
    rect_iou, ell_iou = _iou(rect, poly), (_iou(ell, poly) if ell is not None else 0.0)
    curved, curved_fraction = fit_curved_polygon(poly)
    curved_iou = _iou(curved, poly) if curved is not None else 0.0
    is_curved = curved_fraction >= CURVED_MIN_FRACTION and curved_iou - rect_iou >= CURVE_MIN_GAIN
    if label in ROUND_LABELS and ell_iou >= ROUND_LABEL_MIN_IOU:
        return ell, "ellipse"
    # Curvature is checked first: an arch-topped panel still overlaps its bounding box by ~94%.
    if rect_iou >= TRUE_RECT_MIN_IOU and not is_curved:
        return rect, "rectangle"
    # Boards look tapered in photos (perspective); that is straight-edged deviation, not curvature.
    if label in RECT_LABELS and rect_iou >= RECT_LABEL_MIN_IOU and not is_curved:
        return rect, "rectangle"
    if ell_iou >= ELLIPSE_STRICT_MIN_IOU:
        return ell, "ellipse"
    if is_curved or (label == "ornament" and curved is not None):
        return curved, "curved"
    if rect_iou >= RECT_MIN_IOU and label not in ("ornament",):
        return rect, "rectangle"
    return fit_freeform(poly), "freeform"


def snap_edges(rects: Dict[str, Polygon], tol_x: float, tol_y: float) -> Dict[str, Polygon]:
    """Align nearly-coincident rectangle edges across parts so shelves meet pillars and drawers line up."""
    if not rects:
        return {}
    bounds = {k: list(r.bounds) for k, r in rects.items()}

    def cluster(values: List[Tuple[float, str, int]], tol: float) -> None:
        values.sort()
        group: List[Tuple[float, str, int]] = []
        for item in values + [(float("inf"), "", -1)]:
            if group and item[0] - group[-1][0] > tol:
                mean = sum(v for v, _, _ in group) / len(group)
                for _, key, idx in group:
                    bounds[key][idx] = mean
                group = []
            group.append(item)

    cluster([(b[i], k, i) for k, b in bounds.items() for i in (0, 2)], tol_x)
    cluster([(b[i], k, i) for k, b in bounds.items() for i in (1, 3)], tol_y)
    out = {}
    for k, (x0, y0, x1, y1) in bounds.items():
        out[k] = box(x0, y0, x1, y1) if x1 - x0 > 1 and y1 - y0 > 1 else rects[k]
    return out


def smooth_closed(points: Sequence[Point], iterations: int = 2) -> List[Point]:
    """Chaikin corner cutting for organic jaali shapes (laser paths should not be jagged)."""
    pts = np.asarray(points, float)
    for _ in range(iterations):
        nxt = np.roll(pts, -1, axis=0)
        pts = np.stack([0.75 * pts + 0.25 * nxt, 0.25 * pts + 0.75 * nxt], axis=1).reshape(-1, 2)
    return [tuple(p) for p in pts]


def smooth_jaali(points: Sequence[Point]) -> List[Point]:
    poly = _valid(points)
    if poly is None:
        return list(points)
    ell = fit_ellipse(poly)
    if ell is not None and _iou(ell, poly) >= 0.92:
        return list(ell.exterior.coords)[:-1]
    return smooth_closed(points)


SNAP_TOLERANCE_FRACTION = 0.015  # of subject width/height
MERGE_GAP_FRACTION = 0.03        # gaps up to this size are bridged when grouping parts


def regularize_parts(
    parts: Iterable[Tuple[str, Sequence[Point], str, str]], subject: Tuple[int, int, int, int]
) -> Dict[str, Tuple[Polygon, FittedShape]]:
    """Fit each (id, points, shape, label) and align rectangle edges across parts. Unfittable parts are omitted."""
    x0, y0, x1, y1 = subject
    fitted: Dict[str, Tuple[Polygon, FittedShape]] = {}
    custom = set()
    for pid, points, shape, label in parts:
        poly, kind = regularize(points, shape, label)
        if poly is not None:
            fitted[pid] = (poly, kind)
            if shape == "custom":
                custom.add(pid)
    # Hand-adjusted parts are never moved by snapping.
    rects = {pid: poly for pid, (poly, kind) in fitted.items() if kind == "rectangle" and pid not in custom}
    snapped = snap_edges(rects, SNAP_TOLERANCE_FRACTION * (x1 - x0), SNAP_TOLERANCE_FRACTION * (y1 - y0))
    return {pid: (snapped.get(pid, poly), kind) for pid, (poly, kind) in fitted.items()}


def merge_outlines(outlines: Sequence[Sequence[Point]], subject: Tuple[int, int, int, int]) -> List[Point]:
    """Union of several traced outlines; small gaps are bridged, disjoint pieces fall back to their convex hull."""
    polys = [p for p in (_valid(o) for o in outlines) if p is not None]
    if not polys:
        return []
    x0, y0, x1, y1 = subject
    gap = MERGE_GAP_FRACTION * min(x1 - x0, y1 - y0) / 2
    merged = make_valid(unary_union([make_valid(q) for q in polys]))   # overlapping traced parts: never build a MultiPolygon by hand
    closed = merged.buffer(gap, join_style=2).buffer(-gap, join_style=2)
    if isinstance(closed, MultiPolygon) and not closed.is_empty:
        closed = max(closed.geoms, key=lambda q: q.area) if closed.area > 0.9 * merged.area else merged.convex_hull
    if not isinstance(closed, Polygon) or closed.is_empty:
        closed = merged.convex_hull
    return [(round(x, 1), round(y, 1)) for x, y in list(closed.exterior.coords)[:-1]]


def split_polygon(points: Sequence[Point], line: Sequence[Point], min_fraction: float = 0.01) -> List[List[Point]]:
    """Pieces of a part cut by a polyline. The line's ends are extended so a stroke that stops just short of
    the edge still cuts through; slivers under min_fraction of the area are dropped."""
    poly = _valid(points)
    pts = [tuple(map(float, p)) for p in line]
    if poly is None or len(pts) < 2:
        return []
    reach = 2 * max(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1])

    def extend(a: Point, b: Point) -> Point:  # from b, away from a
        dx, dy = b[0] - a[0], b[1] - a[1]
        n = float(np.hypot(dx, dy)) or 1.0
        return (b[0] + dx / n * reach, b[1] + dy / n * reach)

    cutter = LineString([extend(pts[1], pts[0]), *pts, extend(pts[-2], pts[-1])])
    pieces = [p for p in _flatten(split(poly, cutter)) if p.area >= min_fraction * poly.area]
    return [[(x, y) for x, y in list(p.exterior.coords)[:-1]] for p in sorted(pieces, key=lambda p: (p.bounds[1], p.bounds[0]))]
