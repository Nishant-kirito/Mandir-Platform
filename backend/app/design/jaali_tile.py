"""A jaali strip filled from the library: a clean lattice scaled to the strip's width and tiled along its length.

A 30 px strip in a photo cannot show its lattice, so the pattern is chosen, not traced: the library jaali whose scaled-down
cut-outs and webs both stay at least a cutter wide, preferring the more symmetric design. The caller records that the pattern
was chosen from the library, not read from the photo."""
import math
from typing import List, Optional, Sequence, Tuple

from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from . import library
from .motifs import polygons

BITS_MM = (3.0, 1.5)       # a 3 mm cutter first; a fine lattice needs a 1.5 mm bit (flagged to the shop)
EDGE_MM = 4.0              # solid border kept round the strip
CANDIDATES = 14            # library designs tried (most symmetric first)
MIN_KEEP = 0.9             # share of cut-out / web area that must survive an opening by the cutter
MIN_TILE_MM = 40.0         # a tile shorter than this is not a lattice at this width


def _keep(shape, bit: float) -> float:
    return shape.buffer(-bit / 2).buffer(bit / 2).area / shape.area if shape.area > 0 else 0.0


_cache: dict = {}


def tile_strip(outline: Polygon, entries: Optional[Sequence[library.Entry]] = None
               ) -> Optional[Tuple[library.Entry, List[Polygon], float]]:
    """(library entry, cut-outs in mm, the smallest cutter that cuts them) filling `outline` (a tall strip), or None."""
    x0, y0, x1, y1 = outline.bounds
    key = (round(x1 - x0), round(y1 - y0), id(entries))
    if key not in _cache:
        _cache[key] = next((r for r in (_fill(outline, entries, b) for b in BITS_MM) if r is not None), None)
    r = _cache[key]
    if r is None:
        return None
    e, cut, bit = r
    return e, [affinity.translate(q, x0 - 0.0, y0 - 0.0) for q in cut], bit


def _fill(outline: Polygon, entries: Optional[Sequence[library.Entry]], bit_mm: float):
    """Fill a strip positioned at the origin-relative frame of its bounds (translated back by the caller)."""
    entries = library.load() if entries is None else entries
    ox, oy = outline.bounds[0], outline.bounds[1]
    outline = affinity.translate(outline, -ox, -oy)
    x0, y0, x1, y1 = outline.bounds
    w, h = x1 - x0, y1 - y0
    inner = outline.buffer(-EDGE_MM)
    if w < 4 * EDGE_MM or inner.is_empty:
        return None
    pool = sorted((e for e in entries if e.role == "jaali_strip" and not e.deity and e.quality == "vector"), key=lambda e: -e.symmetry)
    best, best_score = None, 0.0
    for e in pool[:CANDIDATES]:
        ex0, ey0, ex1, ey1 = e.material.bounds
        k = (w - 2 * EDGE_MM) / (ex1 - ex0)               # entry width -> strip width
        tile = k * (ey1 - ey0)
        if tile < MIN_TILE_MM:
            continue
        cuts = []
        for j in range(math.ceil(h / tile)):
            for q in library.cutouts(e):
                cuts.append(affinity.translate(affinity.scale(affinity.translate(q, -ex0, -ey0), k, k, origin=(0, 0)),
                                               x0 + EDGE_MM, y0 + j * tile))
        cut = unary_union(cuts).intersection(inner)
        if cut.is_empty or cut.area < 0.1 * outline.area:
            continue
        web = outline.difference(cut)
        score = min(_keep(cut, bit_mm), _keep(web, bit_mm)) * (0.5 + 0.5 * e.symmetry)
        if min(_keep(cut, bit_mm), _keep(web, bit_mm)) >= MIN_KEEP and score > best_score:
            best, best_score = (e, [s for s in polygons(cut) if s.area > bit_mm * bit_mm], bit_mm), score
    return best
