"""Jaali fill patterns. Every function returns aperture polygons (mm, y up) inside the given region, leaving
solid webs of at least `bar` between apertures and around the edge so the board stays strong."""
import math
from typing import List, Optional

from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from ..schemas import Motif, Pattern, PanelDesign
from .motifs import leaf, place, polygons, teardrop

MIN_FRACTION = 0.35  # clipped edge cells smaller than this share of a full cell are dropped (fragile slivers)


def _clip(cells: List[Polygon], region: Polygon, keep_out: Optional[Polygon], full_area: float) -> List[Polygon]:
    out = []
    for c in cells:
        g = c.intersection(region)
        if keep_out is not None:
            g = g.difference(keep_out)
        for p in polygons(g):
            if p.area >= MIN_FRACTION * full_area:
                out.append(p)
    return out


def grid(region: Polygon, cols: int, rows: int, bar: float, keep_out: Optional[Polygon] = None) -> List[Polygon]:
    minx, miny, maxx, maxy = region.bounds
    cw, ch = (maxx - minx - bar) / cols, (maxy - miny - bar) / rows
    if cw <= bar or ch <= bar:
        return []
    cells = [
        box(minx + bar + i * cw, miny + bar + j * ch, minx + (i + 1) * cw, miny + (j + 1) * ch)
        for i in range(cols) for j in range(rows)
    ]
    return _clip(cells, region, keep_out, (cw - bar) * (ch - bar))


def diamond(region: Polygon, cols: int, rows: int, bar: float, keep_out: Optional[Polygon] = None) -> List[Polygon]:
    minx, miny, maxx, maxy = region.bounds
    px, py = (maxx - minx) / cols, (maxy - miny) / rows
    hx, hy = px / 2 - bar * 0.75, py / 2 - bar * 0.75
    if hx <= 0 or hy <= 0:
        return []
    cells = []
    for i in range(cols + 1):
        for j in range(rows + 1):
            for ox, oy in ((0.0, 0.0), (0.5, 0.5)):
                cx, cy = minx + (i + ox) * px, miny + (j + oy) * py
                cells.append(Polygon([(cx - hx, cy), (cx, cy + hy), (cx + hx, cy), (cx, cy - hy)]))
    return _clip(cells, region.buffer(-bar), keep_out, 2 * hx * hy)


def flower(region: Polygon, cols: int, rows: int, bar: float, keep_out: Optional[Polygon] = None) -> List[Polygon]:
    minx, miny, maxx, maxy = region.bounds
    cw, ch = (maxx - minx) / cols, (maxy - miny) / rows
    r = min(cw, ch) / 2 - bar
    if r <= bar:
        return []
    cells = []
    for i in range(cols):
        for j in range(rows):
            cx, cy = minx + (i + 0.5) * cw, miny + (j + 0.5) * ch
            petals = [Point(cx + dx * r / 2, cy + dy * r / 2).buffer(r / 2, 16) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            cells.append(unary_union(petals))
    return _clip(cells, region, keep_out, math.pi * r * r * 0.6)


def mandala(cx: float, cy: float, r_outer: float, r_inner: float, bar: float) -> List[Polygon]:
    """Rings of lotus petals pointing outwards, alternately offset, around a solid central medallion."""
    holes = []
    r = r_inner + bar
    ring = 0
    while True:
        size = max(bar * 3, 0.16 * (r_outer - r_inner) + 0.12 * (r - r_inner))
        if r + size > r_outer:
            break
        n = max(8, int(2 * math.pi * (r + size / 2) / (size * 0.62 + bar)))
        n -= n % 2
        width = min(size * 0.55, 2 * math.pi * (r + size * 0.35) / n - bar)
        for k in range(n):
            a = 2 * math.pi * (k + 0.5 * (ring % 2)) / n
            px, py = cx + (r + size / 2) * math.cos(a), cy + (r + size / 2) * math.sin(a)
            holes.append(leaf(px, py, size - bar * 0.5, max(width, bar), math.degrees(a)))
        r += size + bar * 0.8
        ring += 1
    return holes


def medallion_window(cx: float, cy: float, r: float, bar: float) -> Polygon:
    return Point(cx, cy).buffer(r + bar, 48)


def _cnc_cells(cells: List[Polygon], region: Polygon, bar: float, keep_out: Optional[Polygon] = None,
               shrink: bool = True) -> List[Polygon]:
    """Traced / tiled apertures made cuttable: traced cells (centre line to centre line) are shrunk by half a web so
    every bar is `bar` wide; corners eased; clipped inside the board's margin; slivers dropped."""
    inner = region.buffer(-bar, join_style=2)
    out = []
    for c in cells:
        q = c.buffer(0).buffer(-bar / 2 if shrink else 0.0, join_style=1)
        q = q.buffer(-bar * 0.15, join_style=1).buffer(bar * 0.15, join_style=1)  # ease sharp corners (≥ cutter radius)
        q = q.intersection(inner)
        if keep_out is not None:
            q = q.difference(keep_out)
        out += [p for p in polygons(q) if not p.buffer(-1.5).is_empty]  # a 3 mm bit must fit
    return out


def traced_cells(board: Polygon, rings, bar: float, keep_out: Optional[Polygon] = None) -> List[Polygon]:
    """Apertures traced from the photo (board-normalised 0..1) mapped onto this board."""
    minx, miny, maxx, maxy = board.bounds
    w, h = maxx - minx, maxy - miny
    cells = [Polygon([(minx + x * w, miny + y * h) for x, y in r]) for r in rings if len(r) >= 3]
    return _cnc_cells(cells, board, bar, keep_out)


def tiled_lattice(board: Polygon, spec, bar: float, keep_out: Optional[Polygon] = None) -> List[Polygon]:
    """A measured periodic lattice tiled over the board, centred on it (so mirrored boards stay identical)."""
    (ax, ay), (bx, by) = spec.v1_mm, spec.v2_mm
    det = ax * by - ay * bx
    if abs(det) < 1e-6:
        return []
    minx, miny, maxx, maxy = board.bounds
    ox, oy = (minx + maxx) / 2, (miny + maxy) / 2
    us, vs = [], []
    for x, y in ((minx, miny), (maxx, miny), (minx, maxy), (maxx, maxy)):
        dx, dy = x - ox, y - oy
        us.append((dx * by - dy * bx) / det)
        vs.append((dy * ax - dx * ay) / det)
    cells = []
    for i in range(int(math.floor(min(us))) - 1, int(math.ceil(max(us))) + 1):
        for j in range(int(math.floor(min(vs))) - 1, int(math.ceil(max(vs))) + 1):
            for hole in spec.holes:
                # Unit-cell coords are centred on the aperture: shift so (0.5, 0.5) sits on a lattice point.
                cells.append(Polygon([(ox + (i + u - 0.5) * ax + (j + v - 0.5) * bx, oy + (i + u - 0.5) * ay + (j + v - 0.5) * by)
                                      for u, v in hole]))
    return _cnc_cells(cells, board, bar, keep_out, shrink=False)  # measured apertures already leave their webs


def fill_panel(region: Polygon, design: PanelDesign, bar: float, motif_scale: float = 0.5, mirror: bool = False,
               board: Optional[Polygon] = None) -> List[Polygon]:
    """Apertures (or carving pockets) for one panel: the pattern plus a central motif. `board` is the area traced
    patterns were measured on (defaults to the region)."""
    if design.pattern in (Pattern.traced, Pattern.lattice):
        board = board or region
        bar = design.web_mm or bar  # the photo's own bar width
        shapes: List[Polygon] = []
        keep = None
        bx0, by0, bx1, by1 = board.bounds
        if design.medallion is not None:
            mx, my, mr = design.medallion
            r = mr * min(bx1 - bx0, by1 - by0)
            centre = (bx0 + mx * (bx1 - bx0), by0 + my * (by1 - by0))
            keep = Point(*centre).buffer(0.7 * r, 64)  # the solid disc; its ring of dots stays traced
            if design.motif != Motif.none:
                shapes += place(design.motif, centre[0], centre[1], 1.1 * r, 1.1 * r)
        elif design.motif != Motif.none and design.pattern == Pattern.lattice:
            cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
            r = 0.18 * min(bx1 - bx0, by1 - by0)
            keep = Point(cx, cy).buffer(r + bar, 64)
            shapes += place(design.motif, cx, cy, 1.45 * r, 1.45 * r)
        if design.pattern == Pattern.traced and design.traced:
            shapes += traced_cells(board, design.traced, bar, keep)
        elif design.pattern == Pattern.lattice and design.lattice is not None:
            shapes += tiled_lattice(board, design.lattice, bar, keep)
        return [s for s in shapes if region.buffer(0.5).contains(s)]
    minx, miny, maxx, maxy = region.bounds
    w, h = maxx - minx, maxy - miny
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    shapes: List[Polygon] = []
    motif_box = None
    if design.motif != Motif.none:
        mw, mh = w * motif_scale, h * motif_scale
        if design.pattern == Pattern.mandala:
            mw = mh = min(w, h) * 0.36
        elif design.pattern == Pattern.plain:
            mw, mh = w * 0.8, h * 0.8
        placed = place(design.motif, cx, cy, mw, mh, mirror=mirror)
        if placed:
            mb = unary_union(placed).bounds
            motif_box = box(*mb).buffer(bar * 2, join_style=2)
            shapes += placed
    if design.pattern == Pattern.grid:
        shapes += grid(region, design.cols, design.rows, bar, motif_box)
    elif design.pattern == Pattern.diamond:
        shapes += diamond(region, design.cols, design.rows, bar, motif_box)
    elif design.pattern == Pattern.flower:
        shapes += flower(region, design.cols, design.rows, bar, motif_box)
    elif design.pattern == Pattern.mandala:
        r_out = min(w, h) / 2
        r_in = (min(w, h) * 0.36) / 2 * 1.25 if design.motif != Motif.none else r_out * 0.15
        shapes += mandala(cx, cy, r_out, r_in, bar)
    return shapes


__all__ = ["grid", "diamond", "flower", "mandala", "fill_panel", "medallion_window", "teardrop"]
