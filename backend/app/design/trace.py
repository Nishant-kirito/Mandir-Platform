"""Trace a board's real jaali from the photo as vector cells, mirror-symmetric and CNC-ready.

Approach (works on a front-on crop of one board; rectify angled boards first):
  1. find the webs (the thin solid bars between apertures) as thin lines of opposite brightness to their
     surroundings (black-hat / top-hat), trying both polarities: backlit jaali has dark webs, jaali in front of a
     dark wall has bright webs. A web seen on either half (or on the opposite side wall) counts for both.
  2. thin the webs to centre lines; the regions between them are the cells (apertures).
  3. keep the cells of the better-observed half and mirror them, so both halves are identical.
  4. large solid regions (medallions) are returned separately so a motif can be placed in them.
Coordinates are board-normalised (x 0..1 left→right, y 0..1 bottom→top). The design shrinks every cell by half the
web width in millimetres, so all bars come out uniform and wider than the cutter.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union

Ring = List[Tuple[float, float]]

TARGET_SIDE = 1000      # px, crops are rescaled so their long side is about this
MIN_CELLS = 12
CELL_MIN, CELL_MAX = 0.0003, 0.04  # share of the board area for one aperture
SOLID_MIN = 0.04        # a solid region larger than this (not touching the border) is a medallion


@dataclass
class Traced:
    cells: List[Ring]                   # aperture outlines
    medallions: List[Tuple[float, float, float, float]] = field(default_factory=list)  # (cx, cy, rx, ry), normalised
    polarity: str = "dark-web"
    web: float = 0.0       # typical web (bar) thickness as a fraction of the board width
    open_area: float = 0.0  # share of the board that is aperture


def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang–Suen thinning to one-pixel centre lines (vectorised)."""
    img = np.pad((mask > 0).astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            P = img
            p2, p3, p4, p5 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:], P[2:, 2:]
            p6, p7, p8, p9 = P[2:, 1:-1], P[2:, :-2], P[1:-1, :-2], P[:-2, :-2]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9]
            B = sum(n.astype(np.int32) for n in nb)
            A = sum(((nb[i] == 0) & (nb[(i + 1) % 8] == 1)).astype(np.int32) for i in range(8))
            c = (P[1:-1, 1:-1] == 1) & (B >= 2) & (B <= 6) & (A == 1)
            if step == 0:
                rm = c & (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                rm = c & (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            if rm.any():
                img[1:-1, 1:-1][rm] = 0
                changed = True
        if not changed:
            return img[1:-1, 1:-1].astype(bool)


def _prep(crop: np.ndarray) -> Tuple[np.ndarray, float]:
    s = TARGET_SIDE / max(crop.shape[:2])
    img = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 0]
    g = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(g)
    return cv2.GaussianBlur(g, (0, 0), max(1.0, 0.4 * s)), s


def _webs(g: np.ndarray, others: List[np.ndarray], dark: bool, k: int, mirror: bool = True) -> np.ndarray:
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    resp = []
    for im in [g, *others]:
        im = cv2.resize(im, (g.shape[1], g.shape[0]))
        r = cv2.morphologyEx(im if dark else 255 - im, cv2.MORPH_BLACKHAT, se)
        resp += [r, r[:, ::-1]] if mirror else [r]  # mirrored: a web seen on either half counts for both
    r = np.max(np.stack(resp), 0)
    _, web = cv2.threshold(r, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.morphologyEx(web, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _cells(web: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    web = web.copy()
    web[[0, -1], :] = 255  # the board's edge closes the outermost cells (the frame, not a web, bounds them)
    web[:, [0, -1]] = 255
    sk = cv2.dilate(thin(web).astype(np.uint8), np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats((sk == 0).astype(np.uint8), connectivity=4)
    area = web.size
    good = np.zeros(n, bool)
    good[1:] = (st[1:, 4] >= CELL_MIN * area) & (st[1:, 4] <= CELL_MAX * area)
    return lab, st, int(good.sum())


def _ring(contour: np.ndarray, w: int, h: int) -> Ring:
    c = cv2.approxPolyDP(contour, max(1.0, 0.002 * max(w, h)), True)[:, 0, :].astype(float)
    return [(x / w, 1 - y / h) for x, y in c]


def trace_lattice(crop: np.ndarray, others: Tuple[np.ndarray, ...] = (), mirror: bool = True,
                  fit_extent: bool = True) -> Optional[Traced]:
    """Cells of the jaali on a front-on board crop. `others` are crops of identical boards (e.g. the opposite side
    wall, already mirrored to match) whose evidence is pooled. None when no convincing lattice is found."""
    if crop.size == 0 or min(crop.shape[:2]) < 24:
        return None
    g, _ = _prep(crop)
    og = [_prep(o)[0] for o in others if o.size and min(o.shape[:2]) >= 24]
    h, w = g.shape
    k = max(9, int(0.05 * min(h, w)) | 1)
    best = None
    for dark in (True, False):
        web = _webs(g, og, dark, k, mirror)
        lab, st, n = _cells(web)
        if best is None or n > best[3]:
            best = (dark, lab, st, n, web)
    dark, lab, st, n, web_mask = best
    sk_len = max(1, int(thin(web_mask).sum()))
    web_px = float((web_mask > 0).sum()) / sk_len  # area / centre-line length = mean thickness
    if n < MIN_CELLS:
        return None

    area = h * w
    accepted = np.zeros(st.shape[0], bool)
    accepted[1:] = (st[1:, 4] >= CELL_MIN * area) & (st[1:, 4] <= CELL_MAX * area)
    # Cells the web tracing merged with the frame or floor (or too small, like the dot ring of a medallion): find them
    # again as apertures (blobs of the opposite brightness to the webs) in what is left.
    leftover = ~accepted[lab] & (lab > 0)
    block = max(15, int(0.04 * min(h, w)) | 1)
    holes = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY if dark else cv2.THRESH_BINARY_INV, block, -3 if dark else 3)
    holes = cv2.morphologyEx(holes & leftover.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    rn, rlab, rst, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    extra_lab = np.where(rlab > 0, rlab + st.shape[0], 0)
    lab = np.where(extra_lab > 0, extra_lab, lab)
    st = np.vstack([st, np.zeros((1, 5), st.dtype), rst[1:]]) if rn > 1 else st
    cells_l: List[Polygon] = []
    cells_r: List[Polygon] = []
    medallions = []
    for i in range(1, st.shape[0]):
        x, y, bw, bh, a = st[i]
        touches = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
        recovered = i > accepted.shape[0]
        if recovered and not any(((x + bw / 2) / w - mx) ** 2 / (mrx ** 2 + 1e-9) + ((y + bh / 2) / h - my) ** 2 / (mry ** 2 + 1e-9) < 1
                                 for mx, my, mrx, mry in medallions):
            continue  # blob recovery only restores the medallion's ring of small dots
        if CELL_MIN * area * (0.15 if recovered else 1) <= a <= CELL_MAX * area:
            m = (lab[y : y + bh, x : x + bw] == i).astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cs:
                continue
            c = max(cs, key=cv2.contourArea) + np.array([x, y])
            ring = _ring(c, w, h)
            if len(ring) < 3:
                continue
            p = Polygon(ring).buffer(0)
            if p.is_empty or p.area <= 0:
                continue
            (cells_l if p.centroid.x <= 0.5 else cells_r).append(p)
        elif a > SOLID_MIN * area and not touches:
            # The medallion is solid surround: its interior region is one big "cell" between webs.
            medallions.append(((x + bw / 2) / w, (y + bh / 2) / h, bw / 2 / w, bh / 2 / h))  # y down for now

    # Drop fragments (occluded by hanging bells / lamps, or carving noise): much smaller than their peers or ragged.
    allc = cells_l + cells_r
    if allc:
        med = float(np.median([p.area for p in allc]))

        def inside(p: Polygon, k: float = 1.0) -> bool:
            return any(((p.centroid.x - cx) / (k * rx)) ** 2 + ((p.centroid.y - (1 - cy)) / (k * ry)) ** 2 < 1 for cx, cy, rx, ry in medallions)

        def keep(p: Polygon) -> bool:
            solid = p.area / max(p.convex_hull.area, 1e-9) >= 0.78
            if inside(p):  # within a medallion only its ring of small dots belongs to the jaali (the motif is placed)
                return solid and p.area < 0.6 * med and not inside(p, 0.72)
            return solid and p.area >= 0.3 * med

        cells_l = [p for p in cells_l if keep(p)]
        cells_r = [p for p in cells_r if keep(p)]

    if not mirror:  # a board that is not symmetric itself (e.g. one of a mirrored pair of side walls)
        out_ns = [p for p in cells_l + cells_r if isinstance(p, Polygon) and p.area > 0]
        return _finish(out_ns, [], dark, web_px, w, fit_extent)

    # The better-observed half (more cells: fewer occlusions, sharper focus) is mirrored onto the other.
    src = cells_l if len(cells_l) >= len(cells_r) else [affinity.scale(p, -1, 1, origin=(0.5, 0)) for p in cells_r]
    out: List[Polygon] = []
    for p in src:
        q = affinity.scale(p, -1, 1, origin=(0.5, 0))
        if p.intersects(q):  # cell on the axis: make it symmetric itself
            u = unary_union([p, q])
            if not isinstance(u, Polygon):
                u = Polygon(max(getattr(u, "geoms", [p]), key=lambda z: z.area).exterior)
            out.append(u)
        else:
            out += [p, q]
    out = [p for p in out if isinstance(p, Polygon) and p.area > 0]
    rings = [[(round(x, 5), round(y, 5)) for x, y in list(p.exterior.coords)[:-1]] for p in out]
    return _finish(out, medallions, dark, web_px, w, fit_extent)


def _finish(out: List[Polygon], medallions, dark: bool, web_px: float, w: int, fit_extent: bool = True) -> "Traced":
    rings = [[(round(x, 5), round(y, 5)) for x, y in list(p.exterior.coords)[:-1]] for p in out]
    meds = []
    for cx, cy, rx, ry in [(mx, 1 - my, mrx, mry) for mx, my, mrx, mry in medallions]:  # keep one per mirrored pair, centred on the axis when it straddles it
        if abs(cx - 0.5) < rx:
            cx = 0.5
        meds.append((round(cx, 4), round(cy, 4), round(rx, 4), round(ry, 4)))
    if rings and fit_extent:  # renormalise to the jaali's own extent (the crop also shows floor / ceiling around the board)
        xs = [x for r in rings for x, _ in r]
        ys = [y for r in rings for _, y in r]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    # Only a jaali that covers (nearly) the whole crop is stretched to it; a motif on a plain board keeps its place
    # and proportions (stretching would turn a round mandala into an oval).
    if rings and fit_extent and min(x1 - x0, y1 - y0) >= 0.7:
        sx, sy = 1 / max(x1 - x0, 1e-6), 1 / max(y1 - y0, 1e-6)
        rings = [[(round((x - x0) * sx, 5), round((y - y0) * sy, 5)) for x, y in r] for r in rings]
        meds = [(round((cx - x0) * sx, 4), round((cy - y0) * sy, 4), round(rx * sx, 4), round(ry * sy, 4)) for cx, cy, rx, ry in meds]
        web_px *= sx
    open_area = float(sum(Polygon(r).area for r in rings))
    return Traced(cells=rings, medallions=sorted(set(meds)), polarity="dark-web" if dark else "bright-web",
                  web=round(web_px / w, 5), open_area=round(open_area, 3))


def trace_blobs(crop: np.ndarray, others: Tuple[np.ndarray, ...] = ()) -> Optional[Traced]:
    """Small, dense lattices (a crown band only tens of pixels tall): apertures as enclosed blobs of contrasting
    brightness, mirrored. Webs are too thin to trace as lines at that resolution."""
    if crop.size == 0 or min(crop.shape[:2]) < 12:
        return None
    g, _ = _prep(crop)
    h, w = g.shape
    block = max(11, int(0.5 * min(h, w)) | 1)
    best = None
    for dark_holes in (False, True):
        masks = []
        for im in [g, *[cv2.resize(_prep(o)[0], (w, h)) for o in others if o.size]]:
            t = cv2.adaptiveThreshold(im, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV if dark_holes else cv2.THRESH_BINARY, block, 2 if dark_holes else -2)
            masks += [t, t[:, ::-1]]
        m = (np.mean(np.stack(masks), 0) >= 0.5).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        ok = [i for i in range(1, n) if CELL_MIN * h * w * 0.3 <= st[i, 4] <= CELL_MAX * h * w
              and st[i, 0] > 0 and st[i, 1] > 0 and st[i, 0] + st[i, 2] < w and st[i, 1] + st[i, 3] < h]
        if best is None or len(ok) > len(best[0]):
            best = (ok, lab, dark_holes)
    ok, lab, dark_holes = best
    if len(ok) < MIN_CELLS:
        return None
    cells = []
    sizes = []
    for i in ok:
        cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        ring = _ring(max(cs, key=cv2.contourArea), w, h)
        if len(ring) >= 3:
            cells.append(ring)
            sizes.append(cv2.contourArea(max(cs, key=cv2.contourArea)))
    med = float(np.median(sizes))
    cells = [c for c, a in zip(cells, sizes) if a <= 4 * med]  # motifs (Om, swastika) are placed by the design, not traced
    return Traced(cells=cells, polarity="dark-holes" if dark_holes else "bright-holes")


@dataclass
class Periodic:
    """A regular repeating lattice: two lattice vectors and one averaged unit cell, in board-normalised units."""

    v1: Tuple[float, float]
    v2: Tuple[float, float]
    origin: Tuple[float, float]
    holes: List[Ring]   # aperture(s) of one unit cell, in lattice coords (u, v in 0..1)
    strength: float     # autocorrelation at the lattice vectors (0..1)

    def tile(self) -> List[Ring]:
        """All apertures over the board (0..1), unclipped."""
        (ax, ay), (bx, by) = self.v1, self.v2
        det = ax * by - ay * bx
        corners = [(0, 0), (1, 0), (0, 1), (1, 1)]
        uv = [((x - self.origin[0]) * by - (y - self.origin[1]) * bx, (y - self.origin[1]) * ax - (x - self.origin[0]) * ay) for x, y in corners]
        us = [u / det for u, _ in uv]
        vs = [v / det for _, v in uv]
        out = []
        for i in range(int(np.floor(min(us))) - 1, int(np.ceil(max(us))) + 1):
            for j in range(int(np.floor(min(vs))) - 1, int(np.ceil(max(vs))) + 1):
                for h in self.holes:
                    out.append([(self.origin[0] + (i + u) * ax + (j + v) * bx, self.origin[1] + (i + u) * ay + (j + v) * by) for u, v in h])
        return out


def periodic_lattice(crop: np.ndarray, others: Tuple[np.ndarray, ...] = (), bins: int = 40) -> Optional[Periodic]:
    """Find a regular lattice by autocorrelation and average all its repeats into one clean unit cell."""
    if crop.size == 0 or min(crop.shape[:2]) < 12:
        return None
    g0, _ = _prep(crop)
    h, w = g0.shape
    stack = [g0.astype(np.float32)] + [cv2.resize(_prep(o)[0], (w, h)).astype(np.float32) for o in others if o.size]
    g = np.mean(stack, 0)
    g = g - cv2.GaussianBlur(g, (0, 0), max(3.0, 0.15 * min(h, w)))  # remove shading, keep the lattice
    f = np.fft.rfft2(g)
    ac = np.fft.irfft2(f * np.conj(f), s=g.shape)
    ac = np.fft.fftshift(ac) / ac.flat[0]
    cy, cx = h // 2, w // 2
    # Candidate repeat vectors: local maxima of the autocorrelation, excluding the centre peak.
    rmin = max(3, int(0.01 * max(h, w)))
    rmax = int(0.25 * min(h, w)) if min(h, w) > 60 else int(0.45 * min(h, w))
    win = ac[cy - rmax : cy + rmax + 1, cx - rmax : cx + rmax + 1]
    peaks = (win == cv2.dilate(win, np.ones((5, 5), np.uint8))) & (win > 0.2)
    ys, xs = np.nonzero(peaks)
    cand = [(float(x - rmax), float(y - rmax), float(win[y, x])) for y, x in zip(ys, xs)
            if rmin <= np.hypot(x - rmax, y - rmax) and (y - rmax > 0 or (y == rmax and x > rmax))]
    if len(cand) < 2:
        return None
    cand.sort(key=lambda c: np.hypot(c[0], c[1]))
    cand = cand[:12]

    def corr_at(dx: float, dy: float) -> float:
        x, y = int(round(cx + dx)), int(round(cy + dy))
        if not (0 <= x < w and 0 <= y < h):
            return 0.0
        return float(ac[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2].max())

    # A true pair of lattice vectors: both strong, and their sum and difference are strong repeats too (side-lobes
    # of the aperture shape are not). Shorter pairs win ties (the primitive cell).
    best_pair, best_score = None, -1.0
    for i, a in enumerate(cand):
        for b in cand[i + 1 :]:
            cross = abs(a[0] * b[1] - a[1] * b[0])
            if cross < 0.5 * np.hypot(a[0], a[1]) * np.hypot(b[0], b[1]):
                continue
            sc = min(a[2], b[2], corr_at(a[0] + b[0], a[1] + b[1]), corr_at(a[0] - b[0], a[1] - b[1]))
            sc -= 0.002 * cross / max(1.0, rmin * rmin)
            if sc > best_score:
                best_pair, best_score = (a, b), sc
    if best_pair is None:
        return None
    a, b = best_pair
    strength = min(a[2], b[2])
    if strength < 0.25:
        return None
    # Average every repeat: bin each pixel by its fractional lattice coordinates.
    det = a[0] * b[1] - a[1] * b[0]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = ((xx * b[1] - yy * b[0]) / det) % 1.0
    v = ((yy * a[0] - xx * a[1]) / det) % 1.0
    iu = np.minimum((u * bins).astype(int), bins - 1)
    iv = np.minimum((v * bins).astype(int), bins - 1)
    acc = np.zeros((bins, bins)), np.zeros((bins, bins))
    np.add.at(acc[0], (iv, iu), g)
    np.add.at(acc[1], (iv, iu), 1)
    cell = acc[0] / np.maximum(acc[1], 1)
    if (acc[1] == 0).any():
        cell[acc[1] == 0] = np.median(cell[acc[1] > 0])
    # Impose the lattice's symmetry on the averaged cell: centre it on the aperture, then average with its 180°
    # rotation (every 2D lattice motif here is centrosymmetric) and, when the lattice vectors are mirror images
    # (diamond / square lattices), with its mirror — a sharp, regular aperture from a blurry photo.
    lo0, hi0 = np.percentile(cell, 5), np.percentile(cell, 95)
    for bright in (True, False):
        sel = cell > (lo0 + hi0) / 2 if bright else cell < (lo0 + hi0) / 2
        if 0.08 < sel.mean() < 0.6:
            break
    ang_u, ang_v = 2 * np.pi * np.arange(bins) / bins, 2 * np.pi * np.arange(bins) / bins
    wsel = sel.astype(float)
    cu = (np.angle((wsel.sum(0) * np.exp(1j * ang_u)).sum()) / (2 * np.pi)) % 1.0
    cv_ = (np.angle((wsel.sum(1) * np.exp(1j * ang_v)).sum()) / (2 * np.pi)) % 1.0
    cell = np.roll(cell, (int(round((0.5 - cv_) * bins)), int(round((0.5 - cu) * bins))), axis=(0, 1))
    variants = [cell, np.roll(cell[::-1, ::-1], (1, 1), axis=(0, 1))]
    if abs(np.hypot(*a[:2]) - np.hypot(*b[:2])) < 0.1 * np.hypot(*a[:2]) and abs(a[0] + b[0]) < 0.15 * abs(a[0] - b[0]) + 1:
        variants += [v.T for v in variants]  # mirror x ↔ swap the two lattice vectors
    cell = np.mean(variants, 0)
    cell = np.tile(cell.astype(np.float32), (3, 3))  # periodic context so apertures crossing the cell edge stay whole
    cell = cv2.GaussianBlur(cell, (3, 3), 0.8)
    lo, hi = np.percentile(cell, 2), np.percentile(cell, 98)
    norm = (np.clip((cell - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    best = None
    for holes_bright in (True, False):
        _, m = cv2.threshold(norm, 0, 1, (cv2.THRESH_BINARY if holes_bright else cv2.THRESH_BINARY_INV) + cv2.THRESH_OTSU)
        frac = m[bins : 2 * bins, bins : 2 * bins].mean()
        if 0.08 < frac < 0.6:  # apertures are the minority; the webs carry the board
            if best is None or abs(frac - 0.35) < abs(best[1] - 0.35):
                best = (m, frac)
    if best is None:
        return None
    m = cv2.morphologyEx(best[0], cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    holes = []
    for c in cs:
        mx, my = c[:, 0, 0].mean() / bins, c[:, 0, 1].mean() / bins
        if not (1 <= mx < 2 and 1 <= my < 2):  # keep each aperture once: the copy centred in the middle tile
            continue
        c = cv2.approxPolyDP(c, 0.6, True)[:, 0, :].astype(float)
        holes.append([((x + 0.5) / bins - 1, (y + 0.5) / bins - 1) for x, y in c])
    if not holes:
        return None
    # Board-normalised lattice vectors (y up) and origin at the image's top-left lattice point.
    v1 = (a[0] / w, -a[1] / h)
    v2 = (b[0] / w, -b[1] / h)
    return Periodic(v1=v1, v2=v2, origin=(0.0, 1.0), holes=holes, strength=round(strength, 3))
