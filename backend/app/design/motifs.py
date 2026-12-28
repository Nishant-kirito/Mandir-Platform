"""Vector motif library: Om, swastika, Ganesha, peacock, kalash, lotus, bell.

Each motif is a set of filled shapes (y up) normalised to fit a unit box centred on the origin. Placed on a
board they become cut-through apertures (backlit jaali) or V-carved pockets. Om comes from Noto Sans
Devanagari (OFL, see assets/NOTICE.txt); the rest are original procedural drawings.
"""
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points, unary_union

from ..schemas import Motif

ASSETS = Path(__file__).parent / "assets"


def polygons(geom) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [p for g in getattr(geom, "geoms", []) for p in polygons(g)]


def ellipse(cx: float, cy: float, rx: float, ry: float, angle: float = 0.0) -> Polygon:
    e = affinity.scale(Point(0, 0).buffer(1.0, 32), rx, ry)
    return affinity.translate(affinity.rotate(e, angle, origin=(0, 0)), cx, cy)


def teardrop(cx: float, cy: float, r: float, length: float, angle_deg: float) -> Polygon:
    """Round end of radius r at (cx, cy), tapering to a point `length` away in direction angle_deg."""
    a = math.radians(angle_deg)
    tip = (cx + length * math.cos(a), cy + length * math.sin(a))
    return MultiPoint(list(Point(cx, cy).buffer(r, 24).exterior.coords) + [tip]).convex_hull


def leaf(cx: float, cy: float, length: float, width: float, angle_deg: float) -> Polygon:
    """Pointed at both ends (vesica), centred on (cx, cy)."""
    r = (length**2 / 4 + width**2 / 4) / width
    d = r - width / 2
    shape = Point(0, d).buffer(r, 48).intersection(Point(0, -d).buffer(r, 48))
    shape = affinity.rotate(shape, angle_deg, origin=(0, 0))
    return affinity.translate(shape, cx, cy)


def bezier(points: Sequence[Tuple[float, float]], n: int = 48) -> np.ndarray:
    pts = np.asarray(points, float)
    out = []
    for t in np.linspace(0, 1, n):
        p = pts.copy()
        while len(p) > 1:
            p = (1 - t) * p[:-1] + t * p[1:]
        out.append(p[0])
    return np.array(out)


def stroke(points: Sequence[Tuple[float, float]], w0: float, w1: float = None) -> Polygon:
    """A brush stroke along a polyline whose width tapers linearly from w0 to w1."""
    pts = np.asarray(points, float)
    w1 = w0 if w1 is None else w1
    widths = np.linspace(w0, w1, len(pts)) / 2
    discs = [Point(p).buffer(r, 12) for p, r in zip(pts, widths)]
    return unary_union([MultiPoint(list(a.exterior.coords) + list(b.exterior.coords)).convex_hull for a, b in zip(discs, discs[1:])])


def normalise(geoms: Iterable[BaseGeometry]) -> List[Polygon]:
    """Scale uniformly so the motif's bounding box fits the unit square centred on the origin."""
    polys = [p for g in geoms for p in polygons(g) if p.area > 0]
    minx, miny, maxx, maxy = unary_union(polys).bounds
    s = 1.0 / max(maxx - minx, maxy - miny)
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    return [affinity.scale(affinity.translate(p, -cx, -cy), s, s, origin=(0, 0)) for p in polys]


def _om() -> List[BaseGeometry]:
    data = json.loads((ASSETS / "om.json").read_text())
    shape = Polygon()
    for ring in data["rings"]:
        shape = shape.symmetric_difference(Polygon(ring).buffer(0))  # even-odd fill, as the font is drawn
    return [shape]


def _swastika() -> List[BaseGeometry]:
    b = 0.17
    arms = [
        box(-b / 2, -0.5, b / 2, 0.5), box(-0.5, -b / 2, 0.5, b / 2),
        box(0, 0.5 - b, 0.5, 0.5), box(0.5 - b, -0.5, 0.5, 0),
        box(-0.5, -0.5, 0, -0.5 + b), box(-0.5, 0, -0.5 + b, 0.5),
    ]
    dots = [Point(sx * 0.25, sy * 0.25).buffer(0.065, 16) for sx in (-1, 1) for sy in (-1, 1)]
    return [unary_union(arms), *dots]


def _ganesha() -> List[BaseGeometry]:
    head = ellipse(0, 0.1, 0.4, 0.44)
    ears = [ellipse(s * 0.6, 0.12, 0.34, 0.42, s * 12) for s in (-1, 1)]
    lobes = [ellipse(s * 0.55, -0.16, 0.2, 0.24, s * -20) for s in (-1, 1)]
    crown = Polygon([(-0.34, 0.4), (0.34, 0.4), (0.27, 0.68), (0.12, 0.8), (0, 1.0), (-0.12, 0.8), (-0.27, 0.68)])
    knob = Point(0, 1.04).buffer(0.06, 16)
    trunk = stroke(bezier([(0, 0.0), (0.06, -0.45), (-0.2, -0.7), (0.05, -0.98), (0.3, -0.78)], 40), 0.24, 0.07)
    tusk = stroke(bezier([(-0.16, -0.22), (-0.26, -0.32), (-0.3, -0.48)], 12), 0.07, 0.02)
    body = unary_union([head, *ears, *lobes, crown, knob, trunk, tusk])
    # Details stay solid (bridged islands when cut): eyes, tilak, crown band, ear folds, trunk folds.
    details = [
        ellipse(-0.16, 0.12, 0.06, 0.035, -10), ellipse(0.16, 0.12, 0.06, 0.035, 10),
        teardrop(0, 0.22, 0.03, 0.14, 90),
        stroke([(-0.3, 0.46), (0, 0.5), (0.3, 0.46)], 0.035),
        *[stroke(bezier([(s * 0.48, 0.38), (s * 0.82, 0.3), (s * 0.7, -0.12)], 16), 0.035) for s in (-1, 1)],
        *[stroke([(-0.07 + dx, y), (0.08 + dx, y - 0.02)], 0.025) for dx, y in ((0.02, -0.3), (-0.04, -0.45), (-0.08, -0.6))],
    ]
    return [body.difference(unary_union(details))]


def _peacock() -> List[BaseGeometry]:
    """Standing peacock facing right with a long cascading tail (as on jaali door panels)."""
    head = Point(0.12, 1.85).buffer(0.07, 24)
    beak = Polygon([(0.17, 1.88), (0.3, 1.84), (0.17, 1.81)])
    crest = [stroke([(0.1, 1.9), (x, 2.04)], 0.02) for x in (0.02, 0.1, 0.18)]
    crest += [Point(x, 2.05).buffer(0.03, 12) for x in (0.02, 0.1, 0.18)]
    neck = stroke(bezier([(0.1, 1.82), (-0.02, 1.68), (0.18, 1.5), (0.04, 1.32)], 24), 0.1, 0.17)
    body = ellipse(0.02, 1.18, 0.17, 0.27, -12)
    tail = []
    for xe in (-0.32, -0.12, 0.08, 0.28):
        curve = bezier([(0.0, 1.0), (xe * 0.4, 0.75), (xe * 1.1, 0.4), (xe * 0.8, 0.05)], 30)
        tail.append(stroke(curve, 0.05, 0.025))
        for t in (0.45, 0.72, 0.99):
            x, y = curve[int(t * (len(curve) - 1))]
            r = 0.055 + 0.03 * t
            tail.append(teardrop(x, y, r, 2.4 * r, 90))
    silhouette = unary_union([head, beak, *crest, neck, body, *tail])
    details = [Point(0.13, 1.86).buffer(0.018, 12)]
    details += [stroke(bezier([(-0.1, 1.3), (0.05, 1.18), (0.1, 1.0)], 12), 0.03), stroke(bezier([(-0.06, 1.38), (0.1, 1.25), (0.15, 1.08)], 12), 0.025)]
    for g in tail:
        if g.geom_type == "Polygon" and len(g.exterior.coords) < 40:  # teardrops: an eye in each feather
            c = g.centroid
            details.append(ellipse(c.x, c.y - 0.012, 0.025, 0.035))
    return [silhouette.difference(unary_union(details))]


def _kalash() -> List[BaseGeometry]:
    pot = unary_union([ellipse(0, 0.38, 0.42, 0.34), box(-0.2, 0.0, 0.2, 0.08), box(-0.17, 0.62, 0.17, 0.76), ellipse(0, 0.78, 0.3, 0.05)])
    pot = pot.difference(unary_union([box(-0.5, 0.42, 0.5, 0.45), box(-0.5, 0.3, 0.5, 0.32)]))
    leaves = [leaf(0.3 * math.cos(math.radians(a)), 0.8 + 0.22 * math.sin(math.radians(a)), 0.36, 0.11, a) for a in (20, 55, 125, 160)]
    coconut = unary_union([ellipse(0, 1.02, 0.16, 0.2), teardrop(0, 1.12, 0.1, 0.32, 90)])
    return [pot, *leaves, coconut]


def _lotus() -> List[BaseGeometry]:
    shapes = [leaf(0, 0.55, 0.9, 0.36, 90)]
    for s in (-1, 1):
        for a, length, w in ((28, 0.8, 0.3), (58, 0.62, 0.24)):
            ang = 90 + s * a
            r = 0.1 + length / 2
            shapes.append(leaf(r * math.cos(math.radians(ang)), 0.08 + r * math.sin(math.radians(ang)), length, w, ang))
    shapes.append(ellipse(0, 0.0, 0.55, 0.07))
    return [p.buffer(-0.012) for p in shapes]


def _bell() -> List[BaseGeometry]:
    prof = [(0.07, 1.0), (0.12, 0.92), (0.19, 0.72), (0.24, 0.48), (0.33, 0.24), (0.45, 0.12)]
    body = Polygon(prof + [(-x, y) for x, y in reversed(prof)])
    rim = box(-0.48, 0.05, 0.48, 0.13)
    loop = Point(0, 1.07).buffer(0.07, 16).difference(Point(0, 1.07).buffer(0.035, 16))
    chain = [ellipse(0, 1.22 + 0.13 * i, 0.03, 0.05) for i in range(4)]
    clapper = Point(0, -0.02).buffer(0.07, 16)
    return [unary_union([body, rim]).difference(box(-0.5, 0.55, 0.5, 0.58)), loop, *chain, clapper]


_BUILDERS: Dict[Motif, Callable[[], List[BaseGeometry]]] = {
    Motif.om: _om,
    Motif.swastika: _swastika,
    Motif.ganesha: _ganesha,
    Motif.peacock: _peacock,
    Motif.kalash: _kalash,
    Motif.lotus: _lotus,
    Motif.bell: _bell,
}


@lru_cache(maxsize=None)
def motif_shapes(motif: Motif) -> Tuple[Polygon, ...]:
    if motif == Motif.none:
        return ()
    return tuple(normalise(_BUILDERS[motif]()))


def aspect(motif: Motif) -> float:
    """Width / height of the motif."""
    shapes = motif_shapes(motif)
    if not shapes:
        return 1.0
    minx, miny, maxx, maxy = unary_union(shapes).bounds
    return (maxx - minx) / (maxy - miny)


CHIRAL = frozenset({Motif.om, Motif.swastika})   # reading direction matters: a flipped Om or swastika is a different symbol


def place(motif: Motif, cx: float, cy: float, w: float, h: float, mirror: bool = False) -> List[Polygon]:
    """The motif scaled uniformly to fit a w × h box centred on (cx, cy). Chiral motifs (Om, swastika) are never flipped,
    even when `mirror` is asked for (a mirrored side panel keeps its Om the right way round)."""
    shapes = motif_shapes(motif)
    if not shapes:
        return []
    mirror = mirror and motif not in CHIRAL
    minx, miny, maxx, maxy = unary_union(shapes).bounds
    s = min(w / (maxx - minx), h / (maxy - miny))
    sx = s * (-1 if mirror else 1)
    return [affinity.translate(affinity.scale(p, sx, s, origin=(0, 0)), cx, cy) for p in shapes]


def bridge(polys: Iterable[Polygon], width: float) -> List[Polygon]:
    """Make cut-outs CNC-safe: every island left inside an aperture (eye, counter) is tied to the board
    by a thin bridge, so no loose piece drops out when the aperture is cut."""
    out, queue = [], [p for p in polys if p.area > 0]
    while queue:
        p = queue.pop()
        if not p.interiors:
            out.append(p)
            continue
        # Shortest tie from the island to the board around the aperture.
        a, b = nearest_points(p.interiors[0], p.exterior)
        tie = LineString([a, b])
        if tie.length < 1e-9:
            out.append(Polygon(p.exterior))
            continue
        ext = affinity.scale(tie, 1 + 2 * width / tie.length, 1 + 2 * width / tie.length, origin=tie.centroid)
        queue.extend(q for q in polygons(p.difference(ext.buffer(width / 2, cap_style=2))) if q.area > width * width)
    return out


def chain_motifs(*placed: Sequence[Polygon]) -> List[Polygon]:
    return [p for group in placed for p in group]


def stroke_line(points: Sequence[Tuple[float, float]], width: float) -> Polygon:
    return LineString(points).buffer(width / 2, cap_style=2, join_style=2)
