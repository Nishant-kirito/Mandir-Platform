"""A workshop CAD drawing (vector PDF) as ground truth for the design.

The drawing's boards are flat-filled paths: the fill colour is the sheet colour (two Corian colours in the marble drawing), the
blue paths are dimension lines. `extract` reads the front elevation into polygons in inches (y up); the result is frozen as JSON
(tests/golden/<name>/cad.json) so tests never need the PDF or PyMuPDF (PyMuPDF is only needed to freeze a new drawing).

`landmarks` reduces a silhouette to the proportions that matter (where the canopy slab and the cabinet begin, how wide the body
is by height), the same way for a drawing and for our design, so the two can be compared directly."""
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.ops import unary_union
from shapely.validation import make_valid

BLUE = (0.11, 0.44, 0.66)       # dimension lines in this drawing's export; skipped
CURVE_STEPS = 8


def _bezier(p0, p1, p2, p3):
    t = np.linspace(0, 1, CURVE_STEPS)[1:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


def _rings(items) -> List[List[Tuple[float, float]]]:
    rings, cur = [], []
    for it in items:
        op = it[0]
        if op == "l":
            if not cur:
                cur = [(it[1].x, it[1].y)]
            cur.append((it[2].x, it[2].y))
        elif op == "c":
            p0 = np.array([it[1].x, it[1].y])
            if not cur:
                cur = [tuple(p0)]
            cur += [tuple(q) for q in _bezier(p0, *(np.array([a.x, a.y]) for a in it[2:5]))]
        elif op == "re":
            r = it[1]
            rings.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)])
        elif op == "qu":
            q = it[1]
            rings.append([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)])
        if op in ("l", "c") and cur and len(cur) > 2 and np.allclose(cur[0], cur[-1], atol=0.05):
            rings.append(cur)
            cur = []
    if len(cur) > 2:
        rings.append(cur)
    return rings


def _polygon(items) -> Optional[Polygon]:
    shape = None
    for ring in _rings(items):
        if len(ring) < 3:
            continue
        poly = make_valid(Polygon(ring))
        shape = poly if shape is None else shape.symmetric_difference(poly)   # even-odd: inner rings are holes
    if shape is None or shape.is_empty:
        return None
    parts = [g for g in getattr(shape, "geoms", [shape]) if isinstance(g, (Polygon, MultiPolygon)) and g.area > 0]
    return unary_union(parts) if parts else None


def extract(pdf: Path, view_y: Tuple[float, float], width_in: float) -> Dict[str, object]:
    """Boards of one view: every filled, non-dimension path whose box lies in view_y (PDF points, y down). The drawing is
    scaled so the widest board spans `width_in`. Returns {'boards': [{colour, wkt}], 'width_in', 'height_in'}."""
    import pymupdf   # only for freezing a new drawing

    page = pymupdf.open(str(pdf))[0]
    found = []
    for d in page.get_drawings():
        fill = d.get("fill")
        if not fill or tuple(round(c, 2) for c in fill) == BLUE:
            continue
        r = d["rect"]
        if r.y0 < view_y[0] or r.y1 > view_y[1]:
            continue
        poly = _polygon(d["items"])
        if poly is not None:
            found.append((tuple(round(c, 2) for c in fill), poly))
    allp = unary_union([p for _, p in found])
    x0, y0, x1, y1 = allp.bounds
    s = width_in / (x1 - x0)
    boards = []
    for colour, p in found:
        q = Polygon([((x - x0) * s, (y1 - y) * s) for x, y in p.exterior.coords]) if isinstance(p, Polygon) else None
        if q is None:   # multipolygon: transform each part
            q = unary_union([Polygon([((x - x0) * s, (y1 - y) * s) for x, y in g.exterior.coords],
                                     [[((x - x0) * s, (y1 - y) * s) for x, y in h.coords] for h in g.interiors]) for g in p.geoms])
        elif p.interiors:
            q = Polygon(q.exterior.coords, [[((x - x0) * s, (y1 - y) * s) for x, y in h.coords] for h in p.interiors])
        boards.append({"colour": list(colour), "wkt": q.simplify(0.02).wkt})
    return {"boards": boards, "width_in": width_in, "height_in": (y1 - y0) * s}


def load(path: Path) -> Dict[str, object]:
    return json.loads(Path(path).read_text())


def boards(view: Dict[str, object]) -> List[Tuple[Tuple[float, ...], object]]:
    """(colour, polygon in inches) of every board of a frozen view ('front' or 'back')."""
    from shapely import wkt
    return [(tuple(b["colour"]), wkt.loads(b["wkt"])) for b in view["boards"]]


def silhouette(view: Dict[str, object]) -> Polygon:
    return unary_union([g.buffer(0.05) for _, g in boards(view)])


BANDS = 60
FULL = 0.85      # a band this covered (of the width) is a slab or the cabinet, not the crown or the gap between pillars


def width_profile(shape, width: float, height: float, bands: int = BANDS) -> np.ndarray:
    """Fraction of `width` covered by material along the middle of each horizontal band, bottom to top."""
    out = []
    for k in range(bands):
        y = (k + 0.5) * height / bands
        out.append(min(1.0, shape.intersection(LineString([(-1.0, y), (width + 1.0, y)])).length / width))
    return np.array(out)


def landmarks(shape, width: float, height: float) -> Dict[str, float]:
    """Proportions of a front elevation as fractions of its height (from the bottom): where the cabinet ends and the open body
    begins, where the full-width canopy slab ends and the crown begins."""
    prof = width_profile(shape, width, height)
    full = prof >= FULL
    full = full | (np.roll(full, 1) & np.roll(full, -1))   # a one-band gap (the shadow line above a skirt) does not end a slab
    n = len(prof)
    cab = int(np.argmin(full)) if not full.all() else n          # bands of full-width cabinet from the floor
    top = n - int(np.argmax(full[::-1])) if full.any() else 0      # highest full-width band
    return {"cabinet_top": cab / n, "slab_top": top / n, "crown_height": 1.0 - top / n}


def profile_error(a, b, width: float, height: float) -> float:
    """Mean absolute difference of the width profiles (0 = same body proportions)."""
    return float(np.abs(width_profile(a, width, height) - width_profile(b, width, height)).mean())


def params_from_cad(cad: Dict[str, object]) -> Dict[str, object]:
    """Design parameters the drawing states outright: overall size, cabinet height, drawer grid, crown and canopy heights,
    shelves per bay. Everything is read from the boards' geometry, not from the drawing's labels (those are only checked)."""
    W, H = float(cad["width_in"]), float(cad["height_in"])
    mm = 25.4
    front = boards(cad["front"])
    lm = landmarks(silhouette(cad["front"]), W, H)
    cabinet = lm["cabinet_top"] * H
    out: Dict[str, object] = {"width_mm": W * mm, "height_mm": H * mm, "depth_mm": float(cad.get("depth_in", 0)) * mm or None,
                              "base_mm": cabinet * mm, "shikhar_mm": lm["crown_height"] * H * mm}
    drawers = [g for _, g in front if g.bounds[3] <= cabinet + 0.5 and (g.bounds[3] - g.bounds[1]) >= 3.0
               and 0.08 * W <= g.bounds[2] - g.bounds[0] <= 0.45 * W and g.bounds[0] > 0.02 * W and g.bounds[2] < 0.98 * W]
    if drawers:
        def groups(vals, tol=1.0):
            out_, last = [], None
            for v in sorted(vals):
                if last is None or v - last > tol:
                    out_.append(v)
                last = v
            return out_
        out["drawers_across"] = len(groups([round(g.bounds[0], 1) for g in drawers]))
        out["drawers_down"] = len(groups([round(g.bounds[1], 1) for g in drawers]))
    shafts = [g for _, g in front if (g.bounds[3] - g.bounds[1]) > 0.15 * H and (g.bounds[2] - g.bounds[0]) < 0.12 * W and g.bounds[0] < 0.3 * W]
    if shafts:
        out["pillar_mm"] = float(np.median([g.bounds[2] - g.bounds[0] for g in shafts])) * mm   # the shaft, not its plinth
    back = boards(cad["back"]) if cad.get("back") else []
    if back:
        panel = max((g for _, g in back if abs(g.centroid.x - W / 2) < 0.03 * W and 0.25 * W < g.bounds[2] - g.bounds[0] < 0.5 * W),
                    key=lambda g: g.area, default=None)
        if panel is not None:
            px0, px1 = panel.bounds[0], panel.bounds[2]
            posts = [g for _, g in back if (g.bounds[3] - g.bounds[1]) > 0.3 * H and abs(g.bounds[2] - px0) < 0.02 * W and g.bounds[0] > 0.1 * W]
            if posts:
                out["mullion_mm"] = (posts[0].bounds[2] - posts[0].bounds[0]) * mm
                if "pillar_mm" in out:   # what is left of the width on each side of the back panel and its posts is the bay
                    out["bay_mm"] = max(0.0, (W * mm - (px1 - px0) * mm - 2 * out["mullion_mm"] - 2 * out["pillar_mm"]) / 2)
        shelf = [g for _, g in back if (g.bounds[3] - g.bounds[1]) < 1.0 and (g.bounds[2] - g.bounds[0]) >= 0.08 * W and g.centroid.x < W / 2]
        out["shelves"] = len({round(g.centroid.y, 0) for g in shelf})
    return {k: v for k, v in out.items() if v}
