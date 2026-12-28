"""Stamps: clean vector ornaments (flowers, leaves, lotus, mandalas, wreaths, vines, crown profiles) that designs are composed
from, instead of tracing a 1000 px photo into blobs.

A stamp is one closed-path drawing normalised to unit height (y up, x from 0). Its geometry is the *material to cut* as the source
file drew it (filled shapes; even-odd holes kept). `min_width_ratio` is its thinnest feature as a fraction of its height, so
whether it survives a given cutter at a given size is a one-line check (`fits_cutter`).

The index is <library>/stamps.json, built by scripts/build_stamps.py from the SVG/DXF packs in <library>/incoming/. Without
an index every function here is a no-op. Entries carry their licence and quality; only `quality in USABLE` can be cut."""
import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from shapely import affinity, wkt
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

from .library import library_dir
from .motifs import polygons

log = logging.getLogger(__name__)

USABLE = frozenset({"vector", "traced"})   # "concept" (line art) and "reference" are not cut-ready
CURVE_STEPS = 12
OPEN_STEPS = 14


@dataclass
class Stamp:
    id: str
    kind: str                  # flower | leaf | lotus | mandala | wreath | vine | crown | artwork
    name: str
    source: str
    licence: str
    quality: str               # vector | traced | concept
    aspect: float              # width / height
    min_width_ratio: float     # thinnest feature / height
    symmetry: float            # overlap with its own left-right mirror, 0..1
    shape: Polygon             # unit height, y up, x in [0, aspect]


def _ring(points) -> Optional[Polygon]:
    pts = [(float(x), float(y)) for x, y in points]
    return Polygon(pts) if len(pts) >= 3 else None


def parse_svg(path: Path):
    """Filled geometry of an SVG (transforms applied, even-odd holes kept) in the file's own units, y down; None if it draws no
    filled shape (stroke-only line art)."""
    from svgelements import SVG, Path as SPath, Shape

    shapes = []
    for el in SVG.parse(str(path), reify=True).elements():
        if not isinstance(el, Shape):
            continue
        fill = getattr(el, "fill", None)
        if fill is None or getattr(fill, "value", None) is None:
            continue
        if str(fill).lower() in ("white", "#ffffff", "none"):
            continue
        sp = SPath(el)
        sp.approximate_arcs_with_cubics()
        acc = None
        for sub in sp.as_subpaths():
            pts = []
            for seg in SPath(sub):
                t = np.linspace(0, 1, 2 if seg.__class__.__name__ == "Line" else CURVE_STEPS)
                pts += [(p.x, p.y) for p in (seg.point(u) for u in t)] if seg.__class__.__name__ != "Move" else []
            poly = _ring(pts)
            if poly is None:
                continue
            poly = make_valid(poly)
            acc = poly if acc is None else acc.symmetric_difference(poly)   # even-odd: inner rings are holes
        if acc is not None and not acc.is_empty:
            shapes.append(acc)
    return unary_union(shapes) if shapes else None


def parse_dxf(path: Path):
    """A DXF panel drawn as an outer frame plus closed cut-out curves (splines/lines/polylines): the *material* (frame minus
    cut-outs, nested curves alternating) in the file's units, y up. None if no closed outlines."""
    import ezdxf
    from shapely.geometry import LineString
    from shapely.ops import polygonize

    msp = ezdxf.readfile(str(path)).modelspace()
    lines = []
    for e in msp:
        try:
            pts = [(p[0], p[1]) for p in e.flattening(0.05)] if e.dxftype() in ("SPLINE", "ARC", "CIRCLE", "ELLIPSE") else \
                  [(p[0], p[1]) for p in e.get_points("xy")] if e.dxftype() == "LWPOLYLINE" else \
                  [(e.dxf.start[0], e.dxf.start[1]), (e.dxf.end[0], e.dxf.end[1])] if e.dxftype() == "LINE" else []
        except Exception:  # noqa: BLE001
            continue
        if len(pts) >= 2:
            lines.append(LineString(pts))
    faces = list(polygonize(unary_union(lines))) if lines else []
    if not faces:
        return None
    material = None
    for f in sorted(faces, key=lambda g: -g.area):
        ring = Polygon(f.exterior)
        material = ring if material is None else material.symmetric_difference(ring)   # nesting depth alternates cut / material
    return material


def normalise(geom, y_down: bool) -> Polygon:
    """Unit height, bottom-left at the origin, y up."""
    if y_down:
        geom = affinity.scale(geom, 1, -1, origin=(0, 0))
    x0, y0, x1, y1 = geom.bounds
    geom = affinity.translate(geom, -x0, -y0)
    h = y1 - y0
    return affinity.scale(geom, 1 / h, 1 / h, origin=(0, 0))


def min_width_ratio(shape) -> float:
    """Thinnest feature (as a fraction of height): the smallest opening radius that removes more than 2% of the area. Capped at 0.1 for chunky shapes."""
    area = shape.area
    if area <= 0:
        return 0.0
    for r in np.geomspace(0.0003, 0.05, OPEN_STEPS):
        if shape.buffer(-r).buffer(r).area < 0.98 * area:
            return float(2 * r)
    return 0.1


def symmetry_of(shape) -> float:
    x0, _, x1, _ = shape.bounds
    twin = affinity.scale(shape, -1, 1, origin=((x0 + x1) / 2, 0))
    u = shape.union(twin).area
    return float(shape.intersection(twin).area / u) if u else 0.0


def make(id_: str, kind: str, name: str, source: str, licence: str, quality: str, geom, y_down: bool) -> Optional[Stamp]:
    geom = make_valid(geom).buffer(0)
    if geom.is_empty or geom.area <= 0:
        return None
    shape = normalise(geom, y_down)
    x0, _, x1, _ = shape.bounds
    return Stamp(id_, kind, name, source, licence, quality, float(x1 - x0), min_width_ratio(shape), symmetry_of(shape), shape)


def fits_cutter(stamp: Stamp, height_mm: float, bit_mm: float) -> bool:
    """The stamp's thinnest feature at this size is at least the cutter's diameter."""
    return stamp.min_width_ratio * height_mm >= bit_mm


@lru_cache(maxsize=2)
def load(path: Optional[str] = None) -> tuple:
    index = Path(path) if path else library_dir() / "stamps.json"
    if not index.exists():
        return ()
    out = []
    for rec in json.loads(index.read_text()):
        try:
            out.append(Stamp(rec["id"], rec["kind"], rec["name"], rec["source"], rec["licence"], rec["quality"], rec["aspect"],
                             rec["min_width_ratio"], rec["symmetry"], wkt.loads(rec["wkt"])))
        except Exception:  # noqa: BLE001
            log.warning("skipping malformed stamp %s", rec.get("id"))
    return tuple(out)


def catalogue(kind: Optional[str] = None, usable: bool = True, stamps: Optional[Sequence[Stamp]] = None) -> List[Stamp]:
    stamps = load() if stamps is None else stamps
    return [s for s in stamps if (kind is None or s.kind == kind) and (not usable or s.quality in USABLE)]


def place(stamp: Stamp, cx: float, cy: float, height: float, angle_deg: float = 0.0, flip: bool = False) -> List[Polygon]:
    """The stamp scaled to `height` mm and centred on (cx, cy), optionally rotated (degrees, ccw) or mirrored."""
    shape = stamp.shape
    x0, y0, x1, y1 = shape.bounds
    if flip:
        shape = affinity.scale(shape, -1, 1, origin=((x0 + x1) / 2, 0))
    shape = affinity.translate(shape, -(x0 + x1) / 2, -(y0 + y1) / 2)
    shape = affinity.scale(shape, height, height, origin=(0, 0))
    if angle_deg:
        shape = affinity.rotate(shape, angle_deg, origin=(0, 0))
    return polygons(affinity.translate(shape, cx, cy))
