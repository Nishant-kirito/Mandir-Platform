"""Compose ornament from library stamps, board by board.

The photo says *where* a board is and *that* it is ornate; the library says what the ornament looks like. A band (border strip,
drawer front, door panel) gets a vine stamp tiled along it; a medallion gets the library Om ringed by a wreath/mandala stamp
chosen by how well it matches what the photo shows. Nothing here traces: every shape comes from a clean vector, scaled and
repeated, and checked against the cutter.

Zones are recorded (`Zone`) so the design can say, for every board, what it was taken to be and what went on it."""
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from . import library, stamps
from .motifs import polygons

BAND_ASPECT = 2.2            # long side / short side: a strip (border, drawer front) rather than a squarish panel
BAND_STAMP_MIN_ASPECT = 1.8  # a stamp used as a run along a band is itself a run
FILL_HEIGHT = 0.7            # of the band's short side: the vine's height
MAX_VINE_MM = 80.0           # an inlaid vine is a hand's width at most, however big the board (a drawer front is not one giant flower)
INSET = 0.08                 # of the short side: plain margin kept round the pattern
MAX_STRETCH = 0.25           # tiles are stretched by at most this to end exactly at the band's ends
BIT_MM = 1.5                 # a stamp must be cuttable with the finest bit we allow (flagged to the shop)
ORNATE_EDGE_DENSITY = 0.06   # share of a board's photo pixels that are edges: below this it is plain


@dataclass
class Zone:
    board: str                 # component key
    kind: str                  # band | panel | medallion | jaali | plain
    stamp: Optional[str]       # library stamp id used, if any
    note: str = ""


def _usable(stamp: stamps.Stamp, height_mm: float, bit: float = BIT_MM) -> bool:
    return stamps.fits_cutter(stamp, height_mm, bit)


def band_stamps(pool: Optional[Sequence[stamps.Stamp]] = None) -> List[stamps.Stamp]:
    """Vine / floral runs: stamps that are themselves long and thin."""
    pool = stamps.load() if pool is None else pool
    return [s for s in pool if s.kind in ("vine", "artwork", "wreath") and s.quality in stamps.USABLE and s.aspect >= BAND_STAMP_MIN_ASPECT]


def fill_band(region: Polygon, pool: Optional[Sequence[stamps.Stamp]] = None, pick: int = 0
              ) -> Optional[Tuple[stamps.Stamp, List[Polygon]]]:
    """A vine run tiled along a strip (horizontal or vertical), as pocket shapes in mm. None when nothing fits the cutter."""
    x0, y0, x1, y1 = region.bounds
    w, h = x1 - x0, y1 - y0
    horizontal = w >= h
    long_, short = (w, h) if horizontal else (h, w)
    height = min(FILL_HEIGHT * short, MAX_VINE_MM)
    candidates = sorted((s for s in band_stamps(pool) if _usable(s, height)), key=lambda s: (-s.symmetry, s.id))
    if not candidates or height < 3.0 * BIT_MM:
        return None
    st = candidates[pick % len(candidates)]
    tile_len = st.aspect * height
    n = max(1, round(long_ / tile_len))
    stretch = (long_ / n) / tile_len
    if abs(stretch - 1.0) > MAX_STRETCH and n > 1:
        n = max(1, int(long_ // tile_len))
        stretch = (long_ / n) / tile_len
    shapes: List[Polygon] = []
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for i in range(n):
        centre = -long_ / 2 + (i + 0.5) * long_ / n
        for q in stamps.place(st, 0.0, 0.0, height):
            q = affinity.scale(q, stretch, 1.0, origin=(0, 0))
            q = affinity.translate(q, centre, 0.0)
            if not horizontal:
                q = affinity.rotate(q, 90, origin=(0, 0))
            shapes.append(affinity.translate(q, cx, cy))
    clip = region.buffer(-INSET * short)
    out = [g for s in shapes for g in polygons(s.intersection(clip)) if g.area > BIT_MM ** 2]
    return (st, out) if out else None


RUN_MAX_SHORT = 90.0          # strips narrower than this get a column of flowers and leaves when no vine is thick enough to cut
RUN_PITCH = 1.5               # spacing of a run, in stamp heights
RUN_MAX_SIZE = 60.0


def fill_run(region: Polygon, pool: Optional[Sequence[stamps.Stamp]] = None) -> Optional[Tuple[str, List[Polygon]]]:
    """A narrow strip filled the way inlay columns are drawn: chunky flowers alternating with leaves along it. Used where no
    vine is thick enough for the cutter. Returns ("<flower id>+<leaf id>", shapes in mm)."""
    pool = stamps.load() if pool is None else pool
    x0, y0, x1, y1 = region.bounds
    w, h = x1 - x0, y1 - y0
    horizontal = w >= h
    long_, short = (w, h) if horizontal else (h, w)
    size = min(0.8 * short, RUN_MAX_SIZE)
    if size < 3.0 * BIT_MM:
        return None
    ok = [s for s in pool if s.quality in stamps.USABLE and _usable(s, size)]
    flowers = sorted((s for s in ok if s.kind == "flower" and 0.8 <= s.aspect <= 1.3), key=lambda s: (-s.symmetry, s.id))
    leaves = sorted((s for s in ok if s.kind == "leaf" and 0.5 <= s.aspect <= 1.6), key=lambda s: (-s.symmetry, s.id))
    if not flowers:
        return None
    flower, leaf = flowers[0], (leaves[0] if leaves else None)
    n = max(1, int(long_ // (RUN_PITCH * size)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    shapes: List[Polygon] = []
    for i in range(n):
        along = -long_ / 2 + (i + 0.5) * long_ / n
        st, scale, angle = (flower, size, 0.0) if (i % 2 == 0 or leaf is None) else (leaf, 0.8 * size, 90.0 if horizontal else 0.0)
        for q in stamps.place(st, 0.0, 0.0, scale, angle):
            shapes.append(affinity.translate(q, cx + (along if horizontal else 0.0), cy + (0.0 if horizontal else along)))
    out = [g for q in shapes for g in polygons(q.intersection(region.buffer(-INSET * short))) if g.area > BIT_MM ** 2]
    return (f"{flower.id}+{leaf.id}" if leaf else flower.id, out) if out else None


def zone_kind(region: Polygon) -> str:
    x0, y0, x1, y1 = region.bounds
    w, h = x1 - x0, y1 - y0
    return "band" if max(w, h) / max(min(w, h), 1e-9) >= BAND_ASPECT else "panel"


def fill_zone(region: Polygon, pool: Optional[Sequence[stamps.Stamp]] = None, pick: int = 0, allow_run: bool = True
              ) -> Optional[Tuple[str, stamps.Stamp, List[Polygon], str]]:
    """Pattern for one ornate board: a band gets a vine run; a panel gets a run across it (the way a drawer front is inlaid)."""
    kind = zone_kind(region)
    target = region
    if kind == "panel":   # a squarish panel: the run across its middle third, so the panel still reads as a panel
        x0, y0, x1, y1 = region.bounds
        w, h = x1 - x0, y1 - y0
        target = box(x0, y0 + h / 3, x1, y1 - h / 3) if w >= h else box(x0 + w / 3, y0, x1 - w / 3, y1)
    got = fill_band(target, pool, pick)
    if got is None:
        tx0, ty0, tx1, ty1 = target.bounds
        if allow_run and min(tx1 - tx0, ty1 - ty0) <= RUN_MAX_SHORT:   # too narrow for any vine: a column of flowers and leaves
            run = fill_run(target, pool)
            if run is not None:
                ids = run[0].split("+")
                first = next((x for x in (pool if pool is not None else stamps.load()) if x.id == ids[0]), None)
                return kind, first, run[1], run[0]
        return None
    return kind, got[0], got[1], got[0].id


# ---- medallion ---------------------------------------------------------------------------------------------------------

RING_MIN_HOLE = 0.25         # of a ring stamp's radius: its open centre (a wreath has one; a filled mandala does not)
RING_MIN_ROUND = 0.55        # how circular the opening must be (min/max radius to the stamp's inner edge)
RING_FIT = 1.18              # the ring's opening is this much the Om disc's radius


def _ring_opening(stamp: stamps.Stamp) -> float:
    """Radius of the stamp's open centre as a fraction of its half-height (0 if filled)."""
    x0, y0, x1, y1 = stamp.shape.bounds
    c = Point((x0 + x1) / 2, (y0 + y1) / 2)
    return float(stamp.shape.distance(c) / max((y1 - y0) / 2, 1e-9))


def _roundness(stamp: stamps.Stamp) -> float:
    """Min / max distance from the centre to the stamp round its opening (1 = a circle; a heart or a bow scores low)."""
    x0, y0, x1, y1 = stamp.shape.bounds
    c = Point((x0 + x1) / 2, (y0 + y1) / 2)
    ds = []
    for k in range(24):
        a = 2 * math.pi * k / 24
        ray = LineString([(c.x, c.y), (c.x + math.cos(a) * (y1 - y0), c.y + math.sin(a) * (y1 - y0))])
        hit = ray.intersection(stamp.shape)
        if not hit.is_empty:
            ds.append(Point(c.x, c.y).distance(hit))
    return min(ds) / max(ds) if ds and max(ds) > 0 else 0.0


def ring_stamps(pool: Optional[Sequence[stamps.Stamp]] = None) -> List[stamps.Stamp]:
    pool = stamps.load() if pool is None else pool
    return [s for s in pool if s.kind in ("wreath", "mandala", "vine", "flower", "lotus") and s.quality in stamps.USABLE
            and 0.8 <= s.aspect <= 1.25 and _ring_opening(s) >= RING_MIN_HOLE and _roundness(s) >= RING_MIN_ROUND]


def medallion_ring(centre: Point, outer_radius: float, traced: Sequence[Polygon] = (), pool: Optional[Sequence[stamps.Stamp]] = None
                   ) -> Optional[Tuple[stamps.Stamp, List[Polygon], float]]:
    """A floral ring for a medallion: the round library wreath that, scaled to `outer_radius`, matches what the photo shows
    around the Om (the traced pattern, when there is one), else the most symmetric. Returns (stamp, shapes, opening radius in
    mm): the Om is sized to that opening, so the ring and the Om stay in the proportion of the stamp."""
    cands = ring_stamps(pool)
    if not cands:
        return None
    best, best_score = None, -1.0
    bounds = (centre.x - 1.3 * outer_radius, centre.y - 1.3 * outer_radius, centre.x + 1.3 * outer_radius, centre.y + 1.3 * outer_radius)
    query = library.soft(library.mask_of(list(traced), bounds)) if traced else None
    for s in cands:
        height = 2 * outer_radius
        if not _usable(s, height):
            continue
        placed = stamps.place(s, centre.x, centre.y, height)
        weight = min(s.shape.area / (math.pi * 0.25 * s.aspect * s.aspect) , 0.6)   # share of its circle that is ink: a full floral ring, not a twig
        score = s.symmetry * 0.2 + weight * 0.5
        if query is not None:
            score += library.soft_iou(query, library.soft(library.mask_of(placed, bounds)))
        if score > best_score:
            best, best_score = (s, placed, _ring_opening(s) * outer_radius), score
    return best


# ---- drawer grid from the detected parts -------------------------------------------------------------------------------

def drawer_columns(boxes: Sequence[Tuple[float, float, float, float]], frame_w: float) -> int:
    """Columns of drawer fronts from detected drawer-front boxes (x0, y0, x1, y1 in px of the frame): the widest row of
    similar-width boxes standing clear of the end blocks. 0 when there is no clear row."""
    mid = [b for b in boxes if b[0] > 0.12 * frame_w and b[2] < 0.88 * frame_w and 0.08 * frame_w < b[2] - b[0] < 0.45 * frame_w]
    best = 0
    for b in mid:
        w = b[2] - b[0]
        row = [o for o in mid if abs(((o[1] + o[3]) / 2) - ((b[1] + b[3]) / 2)) < 0.4 * (b[3] - b[1]) and abs((o[2] - o[0]) - w) < 0.25 * w]
        xs = sorted(o[0] for o in row)
        distinct = [x for i, x in enumerate(xs) if i == 0 or x - xs[i - 1] > 0.5 * w]
        best = max(best, len(distinct))
    return best if best >= 2 else 0


CABINET_MIN_WIDTH = 0.5      # of the frame: a drawer-front part this wide is the cabinet's face, not one drawer
CABINET_MIN_CHANGE = 0.2     # only a clearly different height replaces the fitted one


def cabinet_height_fraction(boxes: Sequence[Tuple[float, float, float, float]], frame_w: float, frame_h: float) -> float:
    """Height of the cabinet as a fraction of the frame, from the top of the widest drawer-front box (x0, y0, x1, y1 in px of the
    frame). 0 when no part is wide enough to be the cabinet's face."""
    wide = [b for b in boxes if (b[2] - b[0]) >= CABINET_MIN_WIDTH * frame_w and b[1] > 0.5 * frame_h]
    if not wide:
        return 0.0
    top = min(b[1] for b in wide)
    return max(0.0, min(1.0, (frame_h - top) / frame_h))


MATCH_KINDS = ("flower", "leaf", "vine", "lotus", "wreath", "mandala", "artwork")
MATCH_MIN_SCORE = 0.08       # below this overlap with the photo's carving nothing is placed


def fill_by_match(region: Polygon, traced: Sequence[Polygon], pool: Optional[Sequence[stamps.Stamp]] = None
                  ) -> Optional[Tuple[stamps.Stamp, List[Polygon]]]:
    """Fill a free-form zone (a crown wing) with the library stamp whose mass best overlaps the photo's carving there, scaled to
    fit the zone and centred. Only the zone's shape and where the photo has ink are used: the stamp itself is a clean vector."""
    pool = stamps.load() if pool is None else pool
    if region.is_empty or not traced:
        return None
    x0, y0, x1, y1 = region.bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bounds = (x0, y0, x1, y1)
    query = library.soft(library.mask_of([q.intersection(region) for q in traced], bounds))
    best, best_score = None, MATCH_MIN_SCORE
    for s in pool:
        if s.kind not in MATCH_KINDS or s.quality not in stamps.USABLE:
            continue
        height = 0.95 * min(y1 - y0, (x1 - x0) / s.aspect)
        if not _usable(s, height):
            continue
        placed = [g for q in stamps.place(s, cx, cy, height) for g in polygons(q.intersection(region))]
        if not placed:
            continue
        score = library.soft_iou(query, library.soft(library.mask_of(placed, bounds)))
        if score > best_score:
            best, best_score = (s, placed), score
    return best
