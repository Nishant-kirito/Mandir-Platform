"""Corner-preserving curve fitting: straight runs stay straight, arcs become true arcs, free curves stay smooth."""
from typing import List, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]

CORNER_TURN_DEG = 50.0       # turning angle (over the probe window) that marks a corner
PROBE_FRACTION = 0.012       # probe window as a fraction of the perimeter
LINE_TOL_FRACTION = 0.004    # max deviation for a straight run, as a fraction of the perimeter
SMOOTH_FRACTION = 0.006      # Gaussian smoothing sigma for free curves, fraction of perimeter
MIN_TOL_PX = 1.2
MAX_TOL_PX = 3.0
MIN_PROBE_PX = 10.0
MAX_PROBE_PX = 14.0
STRAIGHT_REL_TOL = 0.02
MAX_SMOOTH_PX = 4.0
ARC_STEP_DEG = 4.0


def _resample(points: np.ndarray, step: float) -> np.ndarray:
    """Evenly spaced points along a closed polyline."""
    closed = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    if total <= 0:
        return points
    n = max(int(total / step), 8)
    t = np.linspace(0, total, n, endpoint=False)
    x = np.interp(t, cum, closed[:, 0])
    y = np.interp(t, cum, closed[:, 1])
    return np.stack([x, y], axis=1)


def _gauss_closed(pts: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0.5:
        return pts
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.vstack([pts[-r:], pts, pts[:r]])
    return np.stack([np.convolve(padded[:, i], k, mode="valid") for i in range(2)], axis=1)


def _find_corners(pts: np.ndarray, probe: int) -> List[int]:
    n = len(pts)
    prev = pts[np.arange(n) - probe]
    nxt = pts[(np.arange(n) + probe) % n]
    a = pts - prev
    b = nxt - pts
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
    turn = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    corners = []
    for i in range(n):
        window = turn[[(i + d) % n for d in range(-probe, probe + 1)]]
        if turn[i] >= CORNER_TURN_DEG and turn[i] == window.max():
            if not corners or i - corners[-1] > probe:
                corners.append(i)
    return corners


def _line_dev(run: np.ndarray) -> float:
    p, q = run[0], run[-1]
    d = q - p
    norm = np.hypot(*d)
    if norm < 1e-9:
        return float(np.max(np.linalg.norm(run - p, axis=1)))
    return float(np.max(np.abs(np.cross(d, run - p)) / norm))


def _fit_circle(run: np.ndarray) -> Tuple[np.ndarray, float, float] | None:
    x, y = run[:, 0], run[:, 1]
    A = np.stack([x, y, np.ones_like(x)], axis=1)
    b = x**2 + y**2
    try:
        (cx2, cy2, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = cx2 / 2, cy2 / 2
    r2 = c + cx**2 + cy**2
    if r2 <= 0:
        return None
    r = float(np.sqrt(r2))
    resid = float(np.max(np.abs(np.hypot(x - cx, y - cy) - r)))
    return np.array([cx, cy]), r, resid


def _arc_points(run: np.ndarray, center: np.ndarray, r: float) -> np.ndarray:
    ang = np.unwrap(np.arctan2(run[:, 1] - center[1], run[:, 0] - center[0]))
    a0, a1 = ang[0], ang[-1]
    n = max(int(abs(np.degrees(a1 - a0)) / ARC_STEP_DEG), 2)
    t = np.linspace(a0, a1, n + 1)
    return np.stack([center[0] + r * np.cos(t), center[1] + r * np.sin(t)], axis=1)


def _rdp(points: np.ndarray, eps: float) -> np.ndarray:
    if len(points) < 3:
        return points
    d = _line_dev_each(points)
    i = int(np.argmax(d))
    if d[i] > eps:
        left = _rdp(points[: i + 1], eps)
        right = _rdp(points[i:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([points[0], points[-1]])


def _line_dev_each(run: np.ndarray) -> np.ndarray:
    p, q = run[0], run[-1]
    d = q - p
    norm = np.hypot(*d)
    if norm < 1e-9:
        return np.linalg.norm(run - p, axis=1)
    return np.abs(np.cross(d, run - p)) / norm


def fit_curved(points: Sequence[Point]) -> Tuple[List[Point], float]:
    """Returns (outline, curved_fraction). curved_fraction = share of the perimeter that is genuinely curved."""
    raw = np.asarray(points, float)
    if len(raw) < 4:
        return [tuple(p) for p in raw], 0.0
    perim = float(np.sum(np.linalg.norm(np.diff(np.vstack([raw, raw[:1]]), axis=0), axis=1)))
    step = max(perim / 1500, 0.5)
    # Tolerances scale with the part but are capped in pixels so big outlines keep their detail.
    probe = int(np.clip(PROBE_FRACTION * perim, max(3 * step, MIN_PROBE_PX), MAX_PROBE_PX) / step)
    line_tol = float(np.clip(LINE_TOL_FRACTION * perim, MIN_TOL_PX, MAX_TOL_PX))
    sigma = float(np.clip(SMOOTH_FRACTION * perim, 1.5, MAX_SMOOTH_PX)) / step
    # Every decision (corners, straight runs, arcs) is made on the smoothed trace so pixel noise is not "curvature".
    pts = _gauss_closed(_resample(raw, step), sigma)

    corners = _find_corners(pts, probe)
    if len(corners) < 1:
        # A closed curve with no corners (medallion, round boss).
        out = _rdp(np.vstack([pts, pts[:1]]), 0.25 * line_tol)[:-1]
        return [tuple(map(float, p)) for p in out], 1.0

    out: List[np.ndarray] = []
    curved_len = 0.0
    n = len(pts)
    for k, start in enumerate(corners):
        end = corners[(k + 1) % len(corners)]
        idx = np.arange(start, end + (n if end <= start else 0) + 1) % n
        run = pts[idx]
        length = float(np.sum(np.linalg.norm(np.diff(run, axis=0), axis=1)))
        # Long straight edges may bow a little in a photo (lens, perspective) and are still straight.
        if _line_dev(run) <= max(line_tol, STRAIGHT_REL_TOL * length):
            seg = run[[0, -1]]
        else:
            circle = _fit_circle(run) if len(run) >= 5 else None
            if circle is not None and circle[2] <= line_tol and circle[1] < 4 * length:
                seg = _arc_points(run, circle[0], circle[1])
                seg[0], seg[-1] = run[0], run[-1]
            else:
                seg = _rdp(run, 0.25 * line_tol)
            curved_len += length
        out.append(seg[:-1])
    poly = np.vstack(out)
    return [tuple(map(float, p)) for p in poly], curved_len / max(perim, 1e-9)
