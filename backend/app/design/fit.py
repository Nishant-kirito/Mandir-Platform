"""Fit the parametric template to a photo: read structure (not outlines) and turn it into DesignParams.

Coarse to fine:
  1. scene: background removed, depth, symmetry axis, surface orientation (pipeline.scene)
  2. doors / side panels: large boards turned away from the camera, outside the carcass; unwarped flat
  3. vertical stack from long horizontal lines: plinth, drawer base, counter, body, canopy, crown tiers, shikhar
  4. across the body from long vertical lines folded about the axis: pillars, side bays (+ shelves), back panel
  5. what is on each board (pattern, motif) by zero-shot recognition of the (rectified) board crop
Every decision is recorded as evidence with a confidence so the designer can see and override it.
"""
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from pydantic import ValidationError

from ..pipeline.planes import BoardQuad, board_quad, rectify
from ..pipeline.scene import YAW_LEFT, YAW_RIGHT, analyze_scene
from ..schemas import DesignParams, FitEvidence, MandirParameters, Motif, PanelDesign, Pattern
from shapely.geometry import Polygon

from ..schemas import LatticeSpec
from .recognize import MOTIF_PROMPTS, PATTERN_PROMPTS, Recognizer, best
from .trace import periodic_lattice, trace_lattice

MIN_TRACED_CELLS = 20
MIN_WEB_MM = 3.0  # thinnest bar a Corian / MDF jaali keeps (cut with a 3 mm bit)

log = logging.getLogger(__name__)

WORK_SIDE = 1024
FULL_LINE = 0.55       # a structural horizontal line spans this share of the body width
WEAK_LINE = 0.22       # fainter lines, trusted only where other evidence (width steps, drawer divisions) agrees
LONG_VERTICAL = 0.3    # a structural vertical line spans this share of the band it is measured in
MOTIF_MIN = 0.45       # recognition confidence needed to put a motif on a board
PATTERN_MIN = 0.3


@dataclass
class FitResult:
    params: DesignParams
    evidence: List[FitEvidence]
    overlay: np.ndarray
    symmetry: float
    warnings: List[str] = field(default_factory=list)
    # The mandir's frame in photo pixels (left, top, right, bottom): the box the design's width x height maps onto.
    # Measured from the mandir itself (props, a lamp or the wall behind it are excluded), unlike the silhouette's bbox.
    frame_px: Optional[Tuple[float, float, float, float]] = None


@dataclass
class _Door:
    mask: np.ndarray
    quad: BoardQuad
    side: str  # "left" | "right"


# ------------------------------------------------------------------ low-level evidence

def structural_lines(image: np.ndarray, mask: np.ndarray, span_px: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Long horizontal / vertical edges inside the mask (board edges, shelves), ignoring motif texture."""
    g = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.2)
    gy, gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)), np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0))
    m = mask.astype(bool)

    def binar(e):
        t = np.percentile(e[m], 90) if m.any() else e.max()
        return ((e > t) & m).astype(np.uint8)

    w_px, h_px = span_px
    hl = cv2.morphologyEx(binar(gy), cv2.MORPH_OPEN, np.ones((1, max(5, int(0.08 * w_px))), np.uint8))
    vl = cv2.morphologyEx(binar(gx), cv2.MORPH_OPEN, np.ones((max(5, int(0.08 * h_px)), 1), np.uint8))
    return hl.astype(bool), vl.astype(bool)


def _clusters(rows: Sequence[int], gap: int) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for y in sorted(rows):
        if out and y - out[-1][1] <= gap:
            out[-1] = (out[-1][0], y)
        else:
            out.append((y, y))
    return out


def _peaks(profile: np.ndarray, min_value: float, min_dist: int) -> List[int]:
    idx = []
    for i in np.argsort(-profile):
        if profile[i] < min_value:
            break
        if all(abs(i - j) >= min_dist for j in idx):
            idx.append(int(i))
    return sorted(idx)


def _row_extents(mask: np.ndarray, axis: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Left/right edge of the mandir in each row (-1 where empty).

    With an axis, only the continuous run through (or nearest to) the axis counts, bridging small gaps, so
    detached pieces in the same row (a niche's side wall, a lamp) do not widen the mandir."""
    h, w = mask.shape
    left, right = np.full(h, -1.0), np.full(h, -1.0)
    gap = max(3, int(0.015 * w))
    for y in range(h):
        xs = np.flatnonzero(mask[y])
        if len(xs) <= 3:
            continue
        if axis is None:
            left[y], right[y] = np.percentile(xs, 1), np.percentile(xs, 99)
            continue
        breaks = np.flatnonzero(np.diff(xs) > gap)
        starts = np.r_[xs[0], xs[breaks + 1]]
        ends = np.r_[xs[breaks], xs[-1]]
        dist = np.where((starts <= axis) & (axis <= ends), 0, np.minimum(np.abs(starts - axis), np.abs(ends - axis)))
        i = int(np.argmin(dist))
        if dist[i] <= 0.05 * w and ends[i] - starts[i] > 3:
            left[y], right[y] = starts[i], ends[i]
    return left, right


def _find_doors(scene, carcass_x: Tuple[float, float]) -> List[_Door]:
    """Boards turned away from the camera that stick out beyond the carcass: open doors or angled side panels."""
    obj = scene.obj
    ys, xs = np.nonzero(obj)
    oh, ow = ys.max() - ys.min(), xs.max() - xs.min()
    yaw = ((scene.orientation == YAW_LEFT) | (scene.orientation == YAW_RIGHT)) & obj
    outside = np.zeros_like(obj)
    outside[:, : int(carcass_x[0])] = True
    outside[:, int(carcass_x[1]) + 1 :] = True
    n, lab, st, cen = cv2.connectedComponentsWithStats((yaw & outside).astype(np.uint8))
    found: Dict[str, Tuple[float, np.ndarray]] = {}
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 0.01 * obj.sum() or h < 0.3 * oh or w < 0.06 * ow or area / (w * h) < 0.35:
            continue
        side = "left" if cen[i][0] < scene.axis_x else "right"
        if side not in found or area > found[side][0]:
            found[side] = (area, lab == i)
    doors = []
    for side, (_, m) in found.items():
        hull = cv2.convexHull(cv2.findNonZero(m.astype(np.uint8)))
        filled = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(filled, hull, 1)
        quad = board_quad(filled.astype(bool), scene.depth)
        if quad is not None:
            doors.append(_Door(filled.astype(bool), quad, side))
    return doors


def _find_side_walls(scene, rows: Tuple[int, int], axis: float, half_w: float) -> List[_Door]:
    """Fixed side panels of an open shrine: tall boards inside the opening, turned towards the centre (seen at an
    angle because they run front to back), each standing against the pillar on its side."""
    if scene.depth is None:
        return []
    y0, y1 = rows
    h, w = scene.obj.shape
    xs = np.arange(w)[None, :]
    walls = []
    for side, code, sign in (("left", YAW_LEFT, -1), ("right", YAW_RIGHT, 1)):
        zone = np.zeros_like(scene.obj)
        zone[y0:y1] = True
        dist = (xs - axis) * sign  # distance from the axis towards this side
        zone &= (dist > 0.3 * half_w) & (dist < 1.02 * half_w)
        m = (scene.orientation == code) & scene.obj & zone
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        best = None
        for i in range(1, n):
            x, y, bw, bh, area = st[i]
            outer = x if side == "left" else x + bw
            near_edge = abs(abs(outer - axis) - half_w) < 0.3 * half_w
            if bh >= 0.5 * (y1 - y0) and bw >= 0.06 * half_w and area >= 0.3 * bw * bh and near_edge:
                if best is None or area > best[0]:
                    best = (area, lab == i)
        if best is None:
            continue
        hull = cv2.convexHull(cv2.findNonZero(best[1].astype(np.uint8)))
        filled = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(filled, hull, 1)
        quad = board_quad(filled.astype(bool), scene.depth)
        if quad is not None:
            walls.append(_Door(filled.astype(bool), quad, side))
    return walls


def lattice_counts(crop: np.ndarray) -> Optional[Tuple[int, int]]:
    """Cells across and down of a lattice from the period of its edge profile (autocorrelation)."""
    if crop.size == 0 or min(crop.shape[:2]) < 24:
        return None
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(g, 60, 160).astype(np.float32)

    def count(profile: np.ndarray) -> Optional[int]:
        p = profile - profile.mean()
        if not p.any():
            return None
        ac = np.correlate(p, p, "full")[len(p) - 1 :]
        ac /= ac[0]
        lo = max(3, len(p) // 30)
        cand = [i for i in range(lo, len(p) // 2) if ac[i] > 0.25 and ac[i] == ac[max(lo, i - 3) : i + 4].max()]
        return max(1, round(len(p) / cand[0])) if cand else None

    cols, rows = count(e.sum(0)), count(e.sum(1))
    return (cols, rows) if cols and rows else None


def width_bands(widths: np.ndarray, y0: int, y1: int, tol: float) -> List[Tuple[int, int, float]]:
    """Split rows y0..y1 into runs of near-constant width: (start, end, median width). A steadily widening shape
    (a pyramid or dome) breaks into many short runs; boards (crown tiers, canopy) are long constant runs."""
    out: List[Tuple[int, int, float]] = []
    start = y0
    for y in range(y0, y1 + 1):
        seg = widths[start:y]
        if len(seg) and abs(widths[y] - np.median(seg)) > tol:
            out.append((start, y - 1, float(np.median(seg))))
            start = y
    if start <= y1:
        out.append((start, y1, float(np.median(widths[start : y1 + 1]))))
    return out


@dataclass
class DepthLayout:
    """Across-the-body structure read from depth (distances from the axis, px). Depth separates boards standing
    forward (pillars, inner pillars) from recesses (niches, back panel) even when carving hides their edges."""

    back_half: float
    back_level: float
    bay: Optional[Tuple[float, float]] = None      # (inner, outer) distance of a recessed side bay
    mullion: Optional[Tuple[float, float]] = None  # inner pillar between the bay and the back panel
    ramp: bool = False                             # depth climbs steadily from the back: side walls seen at an angle
    ramp_end: float = 0.0                          # where that climb reaches the front (the wall's front edge)


def plateaus(profile: np.ndarray, tol: float, min_len: int) -> List[Tuple[int, int, float]]:
    out, start = [], 0
    for i in range(1, len(profile) + 1):
        if i == len(profile) or abs(profile[i] - np.median(profile[start:i])) > tol:
            if i - start >= min_len:
                out.append((start, i - 1, float(np.median(profile[start:i]))))
            start = i
    return out


def depth_layout(depth: np.ndarray, obj: np.ndarray, axis: float, rows: Tuple[int, int], half_w: float) -> Optional[DepthLayout]:
    y0, y1 = rows
    v = depth[obj]
    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
    n = (depth[y0:y1] - lo) / max(hi - lo, 1e-6)
    col = np.median(n, 0)
    w = depth.shape[1]
    prof = np.array([(col[int(np.clip(axis + d, 0, w - 1))] + col[int(np.clip(axis - d, 0, w - 1))]) / 2 for d in range(int(half_w))])
    if len(prof) < 20:
        return None
    prof = np.convolve(prof, np.ones(5) / 5, mode="same")
    segs = plateaus(prof, tol=0.08, min_len=max(4, int(0.06 * half_w)))
    if not segs or segs[0][0] > 0.05 * half_w:
        return None
    back = segs[0]
    lay = DepthLayout(back_half=float(back[1]), back_level=back[2])
    rest = segs[1:]
    if len(rest) >= 2 and rest[0][2] >= back[2] + 0.15 and rest[1][2] <= rest[0][2] - 0.15 and rest[1][1] - rest[1][0] >= 0.12 * half_w:
        lay.mullion, lay.bay = (rest[0][0], rest[0][1]), (rest[1][0], rest[1][1])
    elif rest and rest[0][2] <= back[2] - 0.05 and rest[0][1] - rest[0][0] >= 0.12 * half_w and any(r[2] >= rest[0][2] + 0.12 for r in rest[1:]):
        lay.bay = (rest[0][0], rest[0][1])
    elif (rest[0][0] if rest else len(prof)) - back[1] > 0.15 * half_w and prof[min(len(prof) - 1, back[1] + int(0.15 * half_w))] > back[2] + 0.12:
        lay.ramp = True
        top = float(np.percentile(prof[back[1]:], 95))
        climb = np.flatnonzero(prof[back[1]:] >= back[2] + 0.9 * (top - back[2]))
        lay.ramp_end = float(back[1] + (climb[0] if len(climb) else len(prof) - back[1]))
    return lay


def depth_arch(depth: np.ndarray, obj: np.ndarray, axis: float, top: int, bottom: int, layout: "DepthLayout", H: int):
    """An arched valance from depth: per column, the first row below the body top where the surface steps back to
    the recess. Its height is read over the side bays when there are any (the valance spans pillar to pillar),
    otherwise at the back panel's edges. Returns (kind, height px) or None; straight boards are left to edges."""
    v = depth[obj]
    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
    n = (depth - lo) / max(hi - lo, 1e-6)
    half = layout.back_half
    centre_cols = np.arange(int(axis - 0.9 * half), int(axis + 0.9 * half), 2)
    if len(centre_cols) < 10 or bottom - top < 20:
        return None
    near = float(np.median(n[top : top + max(3, int(0.03 * H)), centre_cols]))
    if near - layout.back_level < 0.2:
        return None
    thr = (near + layout.back_level) / 2

    def first_far(cols: np.ndarray) -> np.ndarray:
        zone = n[top:bottom][:, cols] < thr
        return np.where(zone.any(0), zone.argmax(0), np.nan).astype(float)

    centre = first_far(centre_cols)
    if np.isnan(centre).mean() > 0.2:
        return None
    u = np.abs(centre_cols - axis) / (0.9 * half)
    if layout.bay is not None:
        b0, b1 = layout.bay
        edge_cols = np.r_[np.arange(int(axis - b1), int(axis - b0), 2), np.arange(int(axis + b0), int(axis + b1), 2)]
        edge = float(np.nanmedian(first_far(edge_cols)))
    else:
        edge = float(np.nanmedian(centre[u > 0.75]))
    apex = float(np.nanpercentile(centre[u < 0.3], 25))  # robust to a bell or lamp hanging at the centre
    if not np.isfinite(edge) or edge < 0.03 * H or edge - apex < 0.3 * edge:
        return None
    curve = np.convolve(np.nan_to_num(centre, nan=edge), np.ones(5) / 5, mode="same")[u < 0.85]
    bumps = sum(1 for i in range(1, len(curve) - 1) if curve[i] < curve[i - 1] and curve[i] <= curve[i + 1] and curve[i] < edge - 0.01 * H)
    return ("scalloped" if bumps >= 3 else "arch"), int(edge)


def equal_divisions(profile: np.ndarray, axis: float, half_width: float, max_n: int = 8, min_support: float = 0.35) -> int:
    """How many equal-width boards (drawers) span axis ± half_width: the largest n whose every expected
    separator is backed by a long vertical line. Robust to stray lines (grain, handles) between them."""
    tol = max(2, int(0.06 * half_width))

    def one(x: float) -> float:
        i = int(round(x))
        return float(profile[max(0, i - tol) : i + tol + 1].max()) if 0 <= i < len(profile) else 0.0

    def support(x: float) -> float:  # symmetric: a separator seen on one side counts for its mirror too
        return max(one(x), one(2 * axis - x))

    best_n = 1
    for n in range(2, max_n + 1):
        xs = [axis - half_width + 2 * half_width * k / n for k in range(1, n)]
        if min(support(x) for x in xs) >= min_support:
            best_n = n
    return best_n


# ------------------------------------------------------------------ fitting

class _Ev:
    def __init__(self):
        self.items: List[FitEvidence] = []

    def add(self, name: str, value, confidence: float, source: str) -> None:
        self.items.append(FitEvidence(name=name, value=str(value), confidence=round(float(np.clip(confidence, 0, 1)), 2), source=source))


def _recognise_panel(recognizer: Optional[Recognizer], crop: np.ndarray, ev: _Ev, name: str, default: PanelDesign,
                     allow_lattice_counts: bool = True) -> PanelDesign:
    if recognizer is None or crop.size == 0:
        ev.add(f"{name} design", f"{default.pattern.value} + {default.motif.value}", 0.2, "default")
        return default
    pat = recognizer.classify(crop, PATTERN_PROMPTS)
    mot = recognizer.classify(crop, MOTIF_PROMPTS)
    pk, pp = best(pat) or ("plain", 0.0)
    mk, mp = best(mot) or ("none", 0.0)
    pattern = Pattern(pk) if pk in Pattern.__members__ and pp >= PATTERN_MIN else Pattern.plain
    motif = Motif(mk) if mk != "none" and mp >= MOTIF_MIN else Motif.none
    if pk == "figure" and motif == Motif.none:
        motif = default.motif
    design = default.model_copy(update={"pattern": pattern, "motif": motif})
    if pattern in (Pattern.grid, Pattern.diamond, Pattern.flower) and allow_lattice_counts:
        counts = lattice_counts(crop)
        if counts:
            design = design.model_copy(update={"cols": int(np.clip(counts[0], 1, 16)), "rows": int(np.clip(counts[1], 1, 30))})
    ev.add(f"{name} pattern", pattern.value, pp, "recognition")
    ev.add(f"{name} motif", motif.value, mp if motif != Motif.none else 1 - mp, "recognition")
    return design


def board_from_details(details: Sequence[np.ndarray], front: np.ndarray, quad_front: Sequence[Tuple[float, float]],
                       w_mm: float, h_mm: float) -> Optional[np.ndarray]:
    """The board unwarped from a close-up photo that fully shows it (sharper than the front photo). The close-up is
    registered to the front photo and the board's corners (TL, TR, BR, BL in front px) are mapped into it; the
    close-up with the most pixels on the board wins."""
    from ..pipeline.multiview import _register

    best = None
    for d in details:
        H = _register(d, front)  # close-up px -> front px
        if H is None:
            continue
        pts = cv2.perspectiveTransform(np.array([quad_front], np.float32), np.linalg.inv(H))[0]
        h, w = d.shape[:2]
        if pts[:, 0].min() < -2 or pts[:, 1].min() < -2 or pts[:, 0].max() > w + 2 or pts[:, 1].max() > h + 2:
            continue  # the close-up does not show the whole board
        area = cv2.contourArea(pts)
        if best is None or area > best[0]:
            best = (area, pts, d)
    if best is None:
        return None
    _, pts, d = best
    k = min(4.0, 1600 / max(w_mm, h_mm))
    W, H_ = max(2, int(w_mm * k)), max(2, int(h_mm * k))
    M = cv2.getPerspectiveTransform(pts.astype(np.float32), np.array([[0, 0], [W - 1, 0], [W - 1, H_ - 1], [0, H_ - 1]], np.float32))
    return cv2.warpPerspective(d, M, (W, H_), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def flat_board(image: np.ndarray, door: "_Door", s: float, w_mm: float, h_mm: float) -> np.ndarray:
    """A board seen at an angle, unwarped to front-on from the full-resolution photo; right-side boards are flipped
    so every flat reads as the left one (the right board is its mirror)."""
    quad = BoardQuad([(x / s, y / s) for x, y in door.quad.corners], door.quad.near_edge)
    flat = rectify(image, quad, w_mm, h_mm, px_per_mm=min(2.0, 1200 / max(h_mm, 1)))
    return np.ascontiguousarray(flat[:, ::-1] if door.side == "right" else flat)


def trace_panel(crop: np.ndarray, size_mm: Tuple[float, float], design: PanelDesign, ev: "_Ev", name: str,
                others: Tuple[np.ndarray, ...] = (), allow_cells: bool = True, mirror: bool = True) -> PanelDesign:
    """Replace a recognised pattern with the board's own jaali, traced from the photo (cells), or its measured repeat
    (lattice). Keeps the recognised motif for the medallion. Unchanged when nothing convincing is found."""
    w_mm, h_mm = size_mm
    if allow_cells:
        tr = trace_lattice(crop, others, mirror=mirror, fit_extent=mirror)  # a rectified wall flat is exactly the board
        # Quality gate: a real jaali has many apertures and is substantially open; a blurry or very oblique board
        # traces as a few ragged fragments.
        regular, open_frac = 0.0, 0.0
        if tr is not None and tr.cells:
            sol = [Polygon(r).area / max(Polygon(r).convex_hull.area, 1e-9) for r in tr.cells if len(r) >= 3]
            regular = float(np.mean(np.array(sol) >= 0.9)) if sol else 0.0
            # A real jaali fills its region: most of a 6 × 6 grid over it holds apertures (or the medallion). The
            # region is the whole board, or the cells' own extent for a centred motif on a plain board (a mandala).
            xs = [x for r in tr.cells for x, _ in r]
            ys = [y for r in tr.cells for _, y in r]
            x0, y0, bw, bh = 0.0, 0.0, 1.0, 1.0
            if tr.medallions:
                x0, y0 = min(xs), min(ys)
                bw, bh = max(max(xs) - x0, 1e-6), max(max(ys) - y0, 1e-6)
            occ = np.zeros((6, 6), bool)
            for r in tr.cells:
                for x, y in r:
                    occ[min(5, int((y - y0) / bh * 6)), min(5, int((x - x0) / bw * 6))] = True
            for cx, cy, rx, ry in tr.medallions:
                for i in range(6):
                    for j in range(6):
                        u, v = x0 + (j + 0.5) / 6 * bw, y0 + (i + 0.5) / 6 * bh
                        if ((u - cx) / max(rx, 1e-6)) ** 2 + ((v - cy) / max(ry, 1e-6)) ** 2 < 1:
                            occ[i, j] = True
            regular = min(regular, float(occ.mean()) / 0.75)
            open_frac = tr.open_area / (bw * bh)
        if tr is not None and len(tr.cells) >= MIN_TRACED_CELLS and open_frac >= 0.18 and regular >= 0.7:
            med = None
            if tr.medallions:
                cx, cy, rx, ry = max(tr.medallions, key=lambda m: m[2] * m[3])
                med = (cx, cy, round(float((rx * w_mm + ry * h_mm) / 2 / min(w_mm, h_mm)), 4))
            ev.add(f"{name} jaali", f"traced from the photo: {len(tr.cells)} apertures" + (", centre medallion" if med else ""),
                   0.75, "tracing (mirrored)" if mirror else "tracing (both walls pooled)")
            return design.model_copy(update={"pattern": Pattern.traced, "traced": tr.cells, "medallion": med,
                                             "motif": design.motif if med else Motif.none,
                                             "web_mm": round(float(np.clip(tr.web * w_mm, MIN_WEB_MM, 15)), 1)})
        if tr is not None and len(tr.cells) >= MIN_TRACED_CELLS:
            ev.add(f"{name} jaali", "too blurred / oblique in the photo to trace reliably; add a close-up of this panel",
                   0.3, "tracing (rejected)")
    pl = periodic_lattice(crop, others)
    if pl is not None:
        spec = LatticeSpec(v1_mm=(round(pl.v1[0] * w_mm, 2), round(pl.v1[1] * h_mm, 2)),
                           v2_mm=(round(pl.v2[0] * w_mm, 2), round(pl.v2[1] * h_mm, 2)),
                           holes=[[(round(u, 4), round(v, 4)) for u, v in hole] for hole in pl.holes])
        pitch = (np.hypot(*spec.v1_mm), np.hypot(*spec.v2_mm))
        ev.add(f"{name} jaali", f"repeating lattice, pitch {pitch[0]:.0f} × {pitch[1]:.0f} mm", 0.4 + 0.5 * pl.strength,
               "measured repeat")
        # Web from the unit cell: the pitch minus the aperture's extent along it.
        ext = [max(u for u, _ in h) - min(u for u, _ in h) for h in pl.holes]
        web = float(np.clip((1 - max(ext)) * min(pitch), MIN_WEB_MM, 15)) if ext else None
        return design.model_copy(update={"pattern": Pattern.lattice, "lattice": spec, "web_mm": web and round(web, 1)})
    return design


def fit_design(
    image: np.ndarray,
    fg: Optional[np.ndarray],
    depth: Optional[np.ndarray],
    base: MandirParameters,
    recognizer: Optional[Recognizer] = None,
    details: Sequence[np.ndarray] = (),
) -> FitResult:
    h0, w0 = image.shape[:2]
    s = min(1.0, WORK_SIDE / max(h0, w0))
    size = (round(w0 * s), round(h0 * s))
    img = cv2.resize(image, size, interpolation=cv2.INTER_AREA) if s < 1 else image.copy()
    fgw = cv2.resize(fg.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool) if fg is not None and s < 1 else fg
    dw = cv2.resize(depth, size, interpolation=cv2.INTER_LINEAR) if depth is not None and s < 1 else depth

    scene = analyze_scene(img, fgw, dw)
    obj, axis = scene.obj, scene.axis_x
    ev = _Ev()
    warnings: List[str] = []
    ev.add("symmetry axis", f"x = {axis / s:.0f} px", scene.symmetry, "symmetry")
    if scene.symmetry < 0.6:
        warnings.append("The photo is not very symmetric; the design is mirrored anyway, check it against the photo.")

    ys, xs = np.nonzero(obj)
    oy0, oy1 = np.percentile(ys, 0.3), np.percentile(ys, 99.7)
    left, right = _row_extents(obj, axis)
    # The carcass width comes from the lowest part of the mandir, where open doors never reach.
    low = [y for y in range(int(oy1 - 0.12 * (oy1 - oy0)), int(oy1)) if left[y] >= 0]
    carcass_x = (float(np.median(left[low])), float(np.median(right[low]))) if low else (xs.min(), xs.max())
    doors = _find_doors(scene, carcass_x) if scene.depth is not None else []
    if len(doors) == 1 and scene.symmetry >= 0.7:
        ev.add("doors", "one found, the other mirrored", 0.6, "depth + symmetry")
    elif doors:
        ev.add("doors", f"{len(doors)} found", 0.85, "depth")

    body = obj.copy()
    for d in doors:
        body &= ~cv2.dilate(d.mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    left, right = _row_extents(body, axis)
    rows = np.flatnonzero(left >= 0)
    y_top, y_bot = int(np.percentile(rows, 0.3)), int(np.percentile(rows, 99.7))
    H_px = max(y_bot - y_top, 1)
    half = np.where(left >= 0, np.maximum(axis - left, right - axis), 0)
    half = cv2.medianBlur(half.astype(np.float32).reshape(-1, 1), 5).ravel()
    W_px = float(2 * np.percentile(half[y_top : y_bot + 1], 97))
    sx, sy = base.width_mm / W_px, base.height_mm / H_px
    to_mm_y = lambda px: float(px * sy)  # noqa: E731

    band = np.zeros_like(body)
    for y in range(y_top, y_bot + 1):
        if left[y] >= 0:
            band[y, int(left[y]) : int(right[y]) + 1] = True
    hl, vl = structural_lines(img, band, (int(W_px), H_px))

    # ---- full-width horizontal lines split the vertical stack
    frac = np.array([hl[y, int(left[y]) : int(right[y]) + 1].mean() if left[y] >= 0 else 0 for y in range(img.shape[0])])
    full = _clusters([y for y in range(y_top, y_bot + 1) if frac[y] >= FULL_LINE], gap=max(2, int(0.012 * H_px)))
    bounds = [(y_top, y_top)] + full + [(y_bot, y_bot)]
    gaps = [(bounds[i + 1][0] - bounds[i][1], i) for i in range(len(bounds) - 1)]
    _, gi = max(gaps)
    body_top, body_bot = bounds[gi][1], bounds[gi + 1][0]

    # Carving can hide the line under the cornice / crown: the body starts where the outline settles to its width.
    if body_bot - body_top > 0.2 * H_px and body_top <= y_top + 0.02 * H_px:  # no line found above the body
        mid = range(int(body_top + 0.3 * (body_bot - body_top)), int(body_top + 0.7 * (body_bot - body_top)))
        bw = float(np.median([2 * half[y] for y in mid]))
        steady = int(0.08 * H_px)
        tolw = max(3.0, 0.02 * W_px)
        for y in range(body_top, int(body_top + 0.5 * (body_bot - body_top))):
            if np.all(np.abs(2 * half[y : y + steady] - bw) <= tolw):
                if y - body_top > 0.03 * H_px:
                    body_top = y
                break

    # ---- below the body: counter, drawer base, plinth
    below = [c for c in bounds[gi + 1 :] if c[0] >= body_bot]
    counter_group = [c for c in below if c[0] - body_bot <= 0.05 * H_px]
    base_top = counter_group[-1][1] if counter_group else body_bot
    base_h_px = y_bot - base_top
    if base_h_px <= 0.03 * H_px:
        # No full-width line: look lower for a fainter one (dark or carved fronts), confirmed by drawer divisions
        # below it or a change of width at it.
        weak = _clusters([y for y in range(int(y_bot - 0.3 * H_px), int(y_bot - 0.04 * H_px)) if frac[y] >= WEAK_LINE],
                         gap=max(2, int(0.012 * H_px)))
        for a, b in weak:
            below_rows = range(b + 2, int(y_bot - 0.02 * H_px))
            if len(below_rows) < 0.04 * H_px:
                continue
            _, vlb = structural_lines(img, np.isin(np.arange(img.shape[0]), below_rows)[:, None] & band,
                                      (int(W_px), int(5 * len(below_rows))))
            hw_b = float(np.median(half[below_rows.start : below_rows.stop]))
            divided = equal_divisions(vlb[below_rows.start : below_rows.stop].mean(0), axis, hw_b) >= 2
            w_above = float(np.median(2 * half[max(body_top, a - int(0.05 * H_px)) : a]))
            stepped = abs(2 * hw_b - w_above) > 0.008 * W_px
            if divided or stepped:
                body_bot, base_top = a, b
                base_h_px = y_bot - base_top
                break
    plinth_px = 0
    if base_h_px > 0.03 * H_px:
        base_rows = range(base_top, y_bot + 1)
        run_w = right - left  # actual width: the symmetric half-width overstates it when the view is off-centre
        base_w = np.median([run_w[y] for y in base_rows])
        bottom = [y for y in range(y_bot - int(0.15 * H_px), y_bot + 1) if run_w[y] < 0.94 * base_w]
        if len(bottom) > 0.012 * H_px and bottom[-1] >= y_bot - 2:
            plinth_px = y_bot - bottom[0]
    drawers_down, drawers_across = 1, 0
    base_profile = None
    if base_h_px > 0.03 * H_px:
        inner = [c for c in below if base_top + 0.2 * base_h_px < c[0] < y_bot - plinth_px - 0.2 * base_h_px]
        drawers_down = len(inner) + 1
        # Thresholds local to the base: drawer gaps are faint next to the bright, high-contrast body above.
        base_mask = np.zeros_like(band)
        base_mask[base_top : y_bot - plinth_px + 1] = band[base_top : y_bot - plinth_px + 1]
        _, vlb = structural_lines(img, base_mask, (int(W_px), int(5 * base_h_px)))
        vp = vlb[base_top : y_bot - plinth_px + 1].mean(0)
        hw = float(np.median(half[base_top + 1 : y_bot - plinth_px])) if y_bot - plinth_px > base_top + 1 else W_px / 2
        drawers_across = equal_divisions(vp, axis, hw)
        base_profile = (vp, hw)
        ev.add("drawer base", f"{drawers_across} across × {drawers_down} down", 0.65, "edges")
    else:
        ev.add("drawer base", "none", 0.5, "edges")

    # ---- above the body: canopy (flares wider than the body), shikhar (narrowing top), crown tiers
    body_w = float(np.median([2 * half[y] for y in range(body_top, body_bot + 1)])) if body_bot > body_top else W_px
    canopy_px, canopy_over = 0, 0.0
    flare = [y for y in range(y_top, y_top + int(0.12 * H_px)) if 2 * half[y] > 1.03 * body_w]
    if flare and flare[0] <= y_top + 0.01 * H_px:
        end = flare[0]
        while end + 1 in flare:
            end += 1
        canopy_px = end - y_top + 1
        canopy_over = float(np.median(2 * half[y_top : end + 1]) - body_w) / 2
        if body_top < end:
            body_top = end
        ev.add("canopy", f"{to_mm_y(canopy_px):.0f} mm, overhang {canopy_over * sx:.0f} mm", 0.7, "silhouette")
    # Width profile above the body: constant-width runs are boards (crown tiers), a steadily widening top is the
    # shikhar. Faint horizontal lines split runs of equal width (tiers stacked without stepping in).
    start = y_top + canopy_px
    widths2 = 2 * half
    segs = width_bands(widths2, start, body_top - 1, tol=max(3.0, 0.02 * W_px)) if body_top - start > 4 else []
    min_band = 0.025 * H_px
    boards = []
    for a, b, wv in segs:
        if b - a + 1 < min_band or wv < 0.3 * body_w:
            continue
        cuts = [c for c in _clusters([y for y in range(a + int(min_band), b - int(min_band) + 1) if frac[y] >= WEAK_LINE], gap=3)]
        edges_b = [a, *[(c0 + c1) // 2 for c0, c1 in cuts], b]
        boards += [(e0, e1, wv) for e0, e1 in zip(edges_b, edges_b[1:]) if e1 - e0 >= min_band]
    tolw = max(3.0, 0.02 * W_px)
    if len(boards) >= 2 and boards[0][2] > body_w - 2 * tolw:
        # Same width as the body all the way up: the top of the body (cut by its shelves), not a stepped crown.
        if all(abs(wv - body_w) <= 2 * tolw for _, _, wv in boards):
            body_top = boards[0][0]
        boards = []
    shikhar_px = 0
    shikhar_kind = "none"
    first_board = boards[0][0] if boards else body_top
    if first_board - start > 0.03 * H_px and np.median(widths2[start:first_board]) < 0.8 * body_w:
        shikhar_px = first_board - start
        yy = np.arange(start, first_board)
        ww = widths2[yy]
        lin = np.corrcoef(yy, ww)[0, 1] if ww.std() > 0 else 0
        bottom_w = float(np.median(ww[-max(2, len(ww) // 8):]))
        # A broad top resting on the cornice with a raised centre is an arched crest (pediment), not a spire.
        shikhar_kind = "crest" if bottom_w > 0.65 * body_w else ("pyramid" if lin > 0.9 else "dome")
        ev.add("shikhar", f"{shikhar_kind}, {to_mm_y(shikhar_px):.0f} mm", 0.6 + 0.3 * abs(lin), "silhouette")
    tiers, tier_px, step_px = 0, 0.0, 0.0
    if shikhar_kind == "crest" and boards:
        # A crest sits on a cornice: the scrolls down to the widest band belong to the crest, that band is the cornice.
        ca, cb, cw = boards[-1]
        shikhar_px = ca - start
        canopy_px += cb - ca + 1 + (body_top - cb - 1)
        canopy_over = max(canopy_over, (cw - body_w) / 2)
        ev.add("cornice", f"{to_mm_y(cb - ca + 1):.0f} mm, overhang {max(0.0, (cw - body_w) / 2) * sx:.0f} mm", 0.6, "silhouette")
        boards = []
    if len(boards) >= 2:
        tiers = min(len(boards), 6)
        tier_px = float(np.median([b - a for a, b, _ in boards]))
        ws = [wv for _, _, wv in boards]  # top to bottom
        step_px = max(0.0, float(np.mean(np.diff(ws))) / 2)
        ev.add("crown tiers", f"{tiers} × {to_mm_y(tier_px):.0f} mm, stepping in {step_px * sx:.0f} mm", 0.7, "silhouette + edges")
    crown_top = y_top + canopy_px + shikhar_px
    if tiers == 0 and canopy_px == 0 and body_top - crown_top > 0.005 * H_px:
        a, b = crown_top, body_top
        if b - a < 0.08 * H_px:
            canopy_px = b - a
            canopy_over = max(0.0, (float(np.median(2 * half[a:b])) - body_w) / 2)
            ev.add("canopy", f"{to_mm_y(canopy_px):.0f} mm, overhang {canopy_over * sx:.0f} mm", 0.6, "edges + silhouette")

    ev.add("body (opening)", f"{to_mm_y(body_bot - body_top):.0f} mm tall", 0.7, "edges")

    # ---- across the body: pillars, side bays, shelves, back panel
    b0, b1 = body_top + int(0.03 * H_px), body_bot - int(0.03 * H_px)
    hw_body = body_w / 2
    vpb = vl[b0:b1].mean(0) if b1 > b0 else np.zeros(img.shape[1])
    folded = np.array([max(vpb[int(np.clip(axis + d, 0, len(vpb) - 1))], vpb[int(np.clip(axis - d, 0, len(vpb) - 1))]) for d in range(int(hw_body))])
    inner_edges = [d for d in _peaks(folded, LONG_VERTICAL, max(4, int(0.03 * W_px))) if 0.08 * hw_body < d < 0.96 * hw_body]
    inner_edges.sort(reverse=True)
    pillar_px = bay_px = 0.0
    shelves = 0
    if inner_edges and hw_body - inner_edges[0] < 0.3 * hw_body:
        pillar_px = hw_body - inner_edges[0]
        ev.add("pillar width", f"{pillar_px * sx:.0f} mm", 0.6, "edges")
        # The bay's inner edge (bay against the back panel) is often faint; shelves inside it confirm it.
        d1 = inner_edges[0]
        cands = [d for d in _peaks(folded, 0.5 * LONG_VERTICAL, max(4, int(0.03 * W_px))) if 0.25 * hw_body < d < d1 - 0.12 * hw_body]
        if cands:
            d2 = max(cands, key=lambda d: folded[d])
            zone = np.zeros(img.shape[1], bool)
            for sgn in (-1, 1):
                a, b = sorted((axis + sgn * d2, axis + sgn * d1))
                zone[int(a) : int(b) + 1] = True
            zfrac = hl[:, zone].mean(1)
            shelf_rows = [y for y in range(b0, b1) if zfrac[y] > 0.3]  # floating shelves need not span the bay
            shelves = len(_clusters(shelf_rows, gap=max(3, int(0.05 * H_px))))  # a thick shelf shows two edges
            if shelves:
                bay_px = d1 - d2
                ev.add("side bays", f"{bay_px * sx:.0f} mm wide, {shelves} shelves each", 0.6, "edges")
    else:
        ev.add("pillars", "none found", 0.4, "edges")

    # Depth: recessed niches and inner pillars that carving hides from the edge search.
    layout = depth_layout(scene.depth, obj, axis, (b0, b1), hw_body) if scene.depth is not None and b1 - b0 > 20 else None
    mullion_px = 0.0
    if layout is not None and layout.bay is not None and bay_px == 0:
        bin_, bout = layout.bay
        bay_px = bout - bin_
        mullion_px = (layout.mullion[1] - layout.mullion[0]) if layout.mullion else 0.0
        if pillar_px == 0 or hw_body - pillar_px < bout:
            pillar_px = hw_body - bout
            ev.add("pillar width", f"{pillar_px * sx:.0f} mm", 0.6, "depth")
        zone = np.zeros(img.shape[1], bool)
        for sgn in (-1, 1):
            a, b = sorted((axis + sgn * bin_, axis + sgn * bout))
            zone[int(a) : int(b) + 1] = True
        zfrac = hl[:, zone].mean(1)
        shelves = len(_clusters([y for y in range(b0, b1) if zfrac[y] > 0.3], gap=max(3, int(0.05 * H_px))))
        ev.add("side bays", f"{bay_px * sx:.0f} mm wide, {shelves} shelves each" + (f", inner pillars {mullion_px * sx:.0f} mm" if mullion_px else ""),
               0.65, "depth")

    # ---- valance: an arch or straight board hanging at the top of the opening
    valance, valance_px = "none", 0
    cx0, cx1 = int(axis - (hw_body - pillar_px)), int(axis + (hw_body - pillar_px))
    top_zone = range(body_top + 2, body_top + int(0.35 * (body_bot - body_top)))
    arch = None
    if layout is not None:  # where the opening steps back to the recessed panel
        arch = depth_arch(scene.depth, obj, axis, body_top, body_top + int(0.45 * (body_bot - body_top)), layout, H_px)
    if arch is not None:
        valance, valance_px = arch
    elif cx1 - cx0 > 20 and len(top_zone) > 5:
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 2)
        gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
        cols = np.arange(cx0 + 2, cx1 - 2, 2)
        sub = gy[top_zone.start : top_zone.stop][:, cols]
        strong = sub > np.percentile(sub, 97)
        first = np.array([np.argmax(c) if c.any() else -1 for c in strong.T], float)
        ok = first >= 0
        if ok.mean() > 0.8:
            u = (cols[ok] - axis) / max(cx1 - axis, 1)
            yv = first[ok]
            a2, a1, a0 = np.polyfit(u, yv, 2)
            resid = np.abs(yv - np.polyval((a2, a1, a0), u)).mean()
            # A real arch is one smooth curve rising towards the centre, not steps (shelves, lights).
            order = np.argsort(u)
            steps = np.abs(np.diff(yv[order]))
            smooth = steps.max() < 0.03 * H_px if len(steps) else False
            rising = np.mean(np.diff(yv[order][u[order] < 0]) <= 1) > 0.85 and np.mean(np.diff(yv[order][u[order] > 0]) >= -1) > 0.85
            if a2 > 0.06 * (body_bot - body_top) and abs(a1) < 0.3 * a2 and resid < 0.03 * (body_bot - body_top) and smooth and rising:
                valance, valance_px = "arch", int(a0 + a2)
            elif np.std(yv) < 0.015 * H_px and np.median(yv) > 0.05 * H_px and (frac[body_top + int(np.median(yv))] > 0.4):
                valance, valance_px = "straight", int(np.median(yv))
    ev.add("valance", valance if valance == "none" else f"{valance}, {to_mm_y(valance_px):.0f} mm", 0.65 if arch else 0.5,
           "depth" if arch else "edges")

    if drawers_across <= 1 and base_profile is not None and pillar_px > 0:
        # Drawers between corner blocks (under the pillars) only divide the inner part of the base equally.
        vp_b, hw_b = base_profile
        inner_n = equal_divisions(vp_b, axis, hw_b - pillar_px)
        if inner_n >= 2:
            drawers_across = inner_n
            ev.add("drawer base", f"{drawers_across} drawers between corner blocks", 0.6, "edges")

    # ---- recognition of what is on each board
    def crop(x0, y0, x1, y1) -> np.ndarray:
        x0, x1 = sorted((int(max(0, x0 / s)), int(min(w0, x1 / s))))
        y0, y1 = sorted((int(max(0, y0 / s)), int(min(h0, y1 / s))))
        return image[y0:y1, x0:x1]

    back_half = hw_body - pillar_px - bay_px - mullion_px
    if layout is not None and layout.ramp:
        back_half = layout.back_half  # side walls splay in: the back panel is narrower than the opening
    back_crop = crop(axis - back_half, body_top + valance_px, axis + back_half, body_bot)
    back = _recognise_panel(recognizer, back_crop, ev, "back panel", PanelDesign(pattern=Pattern.mandala, motif=Motif.om))
    back_mm = (2 * back_half * sx, (body_bot - body_top - valance_px) * sy)
    close = None
    if details:
        bx0, bx1, by0, by1 = (axis - back_half) / s, (axis + back_half) / s, (body_top + valance_px) / s, body_bot / s
        close = board_from_details(details, image, [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)], *back_mm)
        if close is not None:
            ev.add("back panel close-up", "used for tracing", 0.9, "close-up photo")
    # The back panel is one unique piece, so its pattern is never mirrored. The mirrored trace is still the reliable way to
    # *find* the centre medallion (a disc is symmetric by nature; the unmirrored trace fails the quality gate on a ragged
    # photo and the Om's position is lost), so it is used for that and its mirrored cells are then discarded: the hybrid step
    # reads the photo's own pattern, unmirrored, and builds the Om from the library at the medallion.
    traced_back = trace_panel(close if close is not None else back_crop, back_mm, back, ev, "back panel")
    back = traced_back.model_copy(update={"traced": None}) if traced_back.pattern == Pattern.traced else traced_back
    back_top = Motif.none
    if recognizer is not None and back_crop.size:
        top = back_crop[: max(1, back_crop.shape[0] // 3)]
        k, p = best(recognizer.classify(top, MOTIF_PROMPTS)) or ("none", 0)
        if k in ("lotus", "kalash") and p >= 0.6 and back.pattern not in (Pattern.traced, Pattern.lattice):
            # (bells in a photo are hanging brass bells, not part of the board)
            back_top = Motif(k)
            ev.add("above the back motif", k, p, "recognition")
    pillar_motif = Motif.none
    if pillar_px > 0.02 * W_px and recognizer is not None:
        pc = crop(axis - hw_body, body_top, axis - hw_body + pillar_px, body_bot)
        scores = recognizer.classify(pc, {"om": MOTIF_PROMPTS["om"], "swastika": MOTIF_PROMPTS["swastika"], "none": "a plain wooden plank",
                                          "inlay": "a column with colourful floral inlay"})
        k, p = best(scores) or ("none", 0)
        if k in ("om", "swastika") and p >= 0.6:
            pillar_motif = Motif(k)
        ev.add("pillar motif", pillar_motif.value, p, "recognition")
    tier = PanelDesign(pattern=Pattern.grid, motif=Motif.om, cols=12, rows=1)
    if tiers:
        a, b, wv = boards[-1]  # the widest, lowest tier shows its pattern best
        tier = _recognise_panel(recognizer, crop(axis - wv / 2, a, axis + wv / 2, b), ev, "crown tier",
                                tier, allow_lattice_counts=False)
        if recognizer is not None:
            # The tiers' motif is their centre medallion (corner swastikas would dominate a full band). Each crop is
            # small, so the tiers vote.
            votes: Dict[str, float] = {}
            for ta, tb, _ in boards:
                th = tb - ta
                for k, p in recognizer.classify(crop(axis - th, ta, axis + th, tb), MOTIF_PROMPTS).items():
                    votes[k] = votes.get(k, 0.0) + p / len(boards)
            k, p = best(votes) or ("none", 0.0)
            if k != "none" and p >= 0.35:
                tier = tier.model_copy(update={"motif": Motif(k)})
                ev.add("crown centre motif", k, p, "recognition (all tiers vote)")
        th = b - a
        band = crop(axis - wv / 2 + 1.2 * th, a + 0.15 * th, axis - 0.6 * th, b - 0.15 * th)  # left run of lattice
        twin = crop(axis + 0.6 * th, a + 0.15 * th, axis + wv / 2 - 1.2 * th, b - 0.15 * th)[:, ::-1]
        if band.size and twin.size:
            tier = trace_panel(band, ((wv / 2 - 1.8 * th) * sx, 0.7 * th * sy), tier, ev, "crown tier",
                               others=(twin,), allow_cells=False)

    # ---- doors / side panels, unwarped to flat
    carcass_w_mm = (body_w * sx) - 0
    side_mode, side_w_mm, side_h_mm = "none", 0.0, 0.0
    side = PanelDesign(pattern=Pattern.grid, motif=Motif.none, cols=3, rows=5)
    back_inset_mm = 0.0
    walls = [] if doors else _find_side_walls(scene, (body_top, body_bot), axis, body_w / 2)
    if walls:
        d = max(walls, key=lambda dd: dd.mask.sum())
        side_mode = "fixed"
        side_h_mm = float((body_bot - body_top) * sy)
        # The panel runs front to back, so its depth extent is the cabinet's inner depth (from the entered depth).
        inner_depth = max(100.0, base.depth_mm - 2 * base.material_thickness)
        side_w_mm = inner_depth
        if layout is not None and layout.ramp:
            # Splayed walls: the back panel is narrower than the opening. The back plane looks smaller from the camera
            # (about 1.6 × the height away for a typical full-height shot), so undo that before measuring.
            shrink = 1.6 * base.height_mm / (1.6 * base.height_mm + base.depth_mm)
            inset_px = (hw_body - pillar_px) - layout.back_half / shrink
            if inset_px > 0.05 * hw_body:
                back_inset_mm = float(min(inset_px * sx, 0.8 * inner_depth))
                side_w_mm = float(np.hypot(inner_depth, back_inset_mm))
                ev.add("side walls splay", f"back panel {back_inset_mm:.0f} mm narrower each side", 0.55, "depth")
        ev.add("side panels", f"{len(walls)} angled jaali wall(s), flat {side_w_mm:.0f} × {side_h_mm:.0f} mm",
               0.8 if len(walls) == 2 else 0.6, "depth")
        if layout is not None and layout.ramp:
            # The measured structure locates each wall exactly: from the pillar's inner edge (front, full opening
            # height) to the back panel's edge (back, foreshortened like the back plane). Better than the depth blob.
            shrink = 1.6 * base.height_mm / (1.6 * base.height_mm + base.depth_mm)
            yc, hh = (body_top + body_bot) / 2, (body_bot - body_top) / 2
            front_x, back_x = min(hw_body - pillar_px, layout.ramp_end or hw_body), layout.back_half
            walls = []
            for sgn, name in ((-1, "left"), (1, "right")):
                xf, xb = axis + sgn * front_x, axis + sgn * back_x
                tl, tr = ((xf, body_top), (xb, yc - hh * shrink)) if sgn < 0 else ((xb, yc - hh * shrink), (xf, body_top))
                bl, br = ((xf, body_bot), (xb, yc + hh * shrink)) if sgn < 0 else ((xb, yc + hh * shrink), (xf, body_bot))
                walls.append(_Door(np.zeros(1, bool), BoardQuad([tl, tr, br, bl], "left" if sgn < 0 else "right"), name))
            d = walls[0]
        flats = [flat_board(image, wd, s, side_w_mm, side_h_mm) for wd in walls]
        if details:  # a close-up of a wall replaces its (oblique, blurry) view in the front photo
            for i, wd in enumerate(walls):
                quad = [(x / s, y / s) for x, y in wd.quad.corners]
                close = board_from_details(details, image, quad, side_w_mm, side_h_mm)
                if close is not None:
                    flats[i] = np.ascontiguousarray(close[:, ::-1] if wd.side == "right" else close)
                    ev.add(f"{wd.side} side panel close-up", "used for tracing", 0.9, "close-up photo")
        flat = flats[[wd is d for wd in walls].index(True)]
        side = _recognise_panel(recognizer, flat, ev, "side panel", side)
        # Both walls are the same board mirrored: pool them so a detail seen on either shows on both.
        others = tuple(f for f, wd in zip(flats, walls) if wd is not d)
        side = trace_panel(flat, (side_w_mm, side_h_mm), side, ev, "side panel", others=others, mirror=False)
    if doors:
        d = max(doors, key=lambda dd: dd.mask.sum())
        tl, tr, br, bl = np.array(d.quad.corners)
        h_px = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
        side_h_mm = float(min(h_px, body_bot - body_top) * sy)
        side_mode = "doors"
        side_w_mm = carcass_w_mm / 2
        ev.add("door size", f"{side_w_mm:.0f} × {side_h_mm:.0f} mm (each closes half the opening)", 0.65, "depth + edges")
        flat = rectify(img, d.quad, side_w_mm, side_h_mm, px_per_mm=min(1.0, 600 / max(side_h_mm, 1)))
        if d.side == "right":
            flat = flat[:, ::-1]  # show it as the left panel; the right one is its mirror
        side = _recognise_panel(recognizer, np.ascontiguousarray(flat), ev, "door", side)

    # Mostly bright surfaces: a white marble / Corian / white-painted mandir (sets the 3D look; prices come from the
    # materials). Warm lighting makes white read as saturated, so brightness decides; wood is markedly darker.
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    finish = "marble" if float(np.median(hsv[..., 2][obj])) / 255 >= 0.6 else "teak"
    ev.add("finish", "white marble / Corian" if finish == "marble" else "wood", 0.6, "colour")

    style = "cabinet" if doors else ("open_shrine" if tiers or shikhar_px else ("wall_unit" if bay_px else "open_shrine"))
    ev.add("style", style, 0.6, "structure")

    def mm(px: float) -> float:
        return round(float(px), 1)

    counter_px = (base_top - body_bot) if base_h_px > 0.03 * H_px else 0
    values = dict(
        style=style, finish=finish, width_mm=base.width_mm, height_mm=base.height_mm, depth_mm=base.depth_mm,
        thickness_mm=base.material_thickness,
        plinth_mm=mm(plinth_px * sy), base_mm=mm(max(0, base_h_px - plinth_px) * sy) if base_h_px > 0.03 * H_px else 0.0,
        drawers_across=int(np.clip(drawers_across, 0, 8)), drawers_down=int(np.clip(drawers_down, 1, 6)),
        counter_overhang_mm=mm(max(0.0, (W_px - np.median(2 * half[base_top:y_bot + 1])) / 2 * sx)) if counter_px else 0.0,
        pillar_mm=mm(pillar_px * sx), pillar_motif=pillar_motif, bay_mm=mm(bay_px * sx), shelves=shelves,
        mullion_mm=mm(mullion_px * sx), back_inset_mm=mm(back_inset_mm),
        back=back, back_top_motif=back_top,
        valance=valance, valance_mm=mm(max(valance_px, 1) * sy) if valance != "none" else 0.0, valance_motif=Motif.none,
        canopy_mm=mm(canopy_px * sy), canopy_overhang_mm=mm(canopy_over * sx),
        crown_tiers=tiers, tier_mm=mm(max(tier_px, 10 / sy) * sy) if tiers else 100.0, tier_step_mm=mm(step_px * sx),
        tier=tier, shikhar=shikhar_kind if shikhar_px else "none", shikhar_mm=mm(shikhar_px * sy),
        finials=bool(tiers), side_panels=side_mode, side_width_mm=mm(side_w_mm), side_height_mm=mm(side_h_mm), side=side,
    )
    values["counter_overhang_mm"] = min(values["counter_overhang_mm"], 150.0)
    values["canopy_overhang_mm"] = min(values["canopy_overhang_mm"], 150.0)
    params = _valid_params(values, warnings)

    overlay = _overlay(img, scene, doors, axis, {
        "top": y_top, "shikhar": y_top + shikhar_px, "body top": body_top, "body bottom": body_bot,
        "base top": base_top, "plinth": y_bot - plinth_px, "bottom": y_bot,
    }, [axis - hw_body + pillar_px, axis + hw_body - pillar_px, axis - back_half, axis + back_half] if pillar_px else [])
    frame_px = ((axis - W_px / 2) / s, y_top / s, (axis + W_px / 2) / s, y_bot / s)
    return FitResult(params=params, evidence=ev.items, overlay=overlay, symmetry=scene.symmetry, warnings=warnings, frame_px=frame_px)


def _valid_params(values: dict, warnings: List[str]) -> DesignParams:
    """Shrink optional elements until the stacked heights fit the overall height."""
    for attempt in range(6):
        try:
            return DesignParams(**values)
        except ValidationError as exc:
            if attempt == 0:
                warnings.append(f"Adjusted the fitted proportions to fit the entered size ({exc.errors()[0]['msg']}).")
            for k in ("shikhar_mm", "tier_mm", "valance_mm", "canopy_mm", "base_mm", "plinth_mm", "pillar_mm", "bay_mm", "tier_step_mm",
                      "mullion_mm", "back_inset_mm"):
                values[k] = values[k] * 0.7
    return DesignParams(width_mm=values["width_mm"], height_mm=values["height_mm"], depth_mm=values["depth_mm"],
                        thickness_mm=values["thickness_mm"])


def _overlay(img: np.ndarray, scene, doors: Sequence[_Door], axis: float, levels: Dict[str, int], verticals: Sequence[float]) -> np.ndarray:
    vis = (img.astype(np.float32) * 0.55 + 255 * 0.45 * (~scene.obj)[..., None]).astype(np.uint8)
    h, w = vis.shape[:2]
    cv2.line(vis, (int(axis), 0), (int(axis), h), (34, 197, 94), 1, cv2.LINE_AA)
    seen = set()
    for name, y in sorted(levels.items(), key=lambda kv: kv[1]):
        if y in seen:
            continue
        seen.add(y)
        cv2.line(vis, (0, int(y)), (w, int(y)), (234, 88, 12), 1, cv2.LINE_AA)
        cv2.putText(vis, name, (6, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (154, 52, 18), 1, cv2.LINE_AA)
    for x in verticals:
        cv2.line(vis, (int(x), 0), (int(x), h), (37, 99, 235), 1, cv2.LINE_AA)
    for d in doors:
        cv2.polylines(vis, [np.array(d.quad.corners, np.int32)], True, (219, 39, 119), 2, cv2.LINE_AA)
    return vis
