"""Mirror helpers shared by the hybrid design and the symmetry audit."""
from typing import List, Optional, Sequence

from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from .motifs import polygons

GLYPH_ZONE_FRACTION = 0.05      # of the width: asymmetric shapes this close to the centre line are glyphs (an Om), not errors
GLYPH_MIN_SELF_IOU = 0.8        # a shape this like its own mirror image is symmetric, so it is simply mirrored
GLYPH_MAX_WIDTH_FRACTION = 0.08  # of the width: a glyph is a compact symbol; anything wider or spidery is a vine and gets mirrored
GLYPH_MIN_SIZE_FRACTION = 0.02   # of the width: a glyph is at least this wide and tall (in area terms); smaller specks are tracing noise
GLYPH_MIN_SOLIDITY = 0.6        # area / convex-hull area


def mirror(g, cx: float):
    return affinity.scale(g, -1, 1, origin=(cx, 0))


HAND_MAX_WIDTH_FRACTION = 0.10  # of the width: a symbol (Om, swastika, flower head) is compact; longer shapes are vines and mirror normally
HAND_MIN_WIDTH_FRACTION = 0.012
HAND_ISOLATION = 1.0            # a symbol stands clear of comparable carving within its own size
HAND_DOMINANCE = 0.6            # ... comparable = at least this share of its area (small leaves around an Om do not count)
HAND_MAX_SELF_IOU = 0.6         # a symbol this like its own mirror image is symmetric anyway


def has_hand(shape, width: float, peers: Sequence = ()) -> bool:
    """A compact, lopsided shape standing out from its surroundings (a traced Om): flipping it makes a different, wrong symbol. Shapes in a vine or
    a cluster of petals are not symbols and mirror normally."""
    x0, y0, x1, y1 = shape.bounds
    w = x1 - x0
    if not (HAND_MIN_WIDTH_FRACTION * width <= w <= HAND_MAX_WIDTH_FRACTION * width) or (y1 - y0) > 2.5 * HAND_MAX_WIDTH_FRACTION * width:
        return False
    reach = HAND_ISOLATION * max(w, y1 - y0)
    if any(o is not shape and o.area >= HAND_DOMINANCE * shape.area and o.distance(shape) < reach for o in peers):
        return False
    twin = affinity.scale(shape, -1, 1, origin=((x0 + x1) / 2, 0))
    union = shape.union(twin).area
    return union > 0 and shape.intersection(twin).area / union < HAND_MAX_SELF_IOU


def mirror_shapes(shapes: Sequence, cx: float, width: float) -> List:
    """Shapes mirrored about the centre line; a handed symbol (see has_hand) moves across but keeps its handedness."""
    out = []
    for s in shapes:
        m = mirror(s, cx)
        if has_hand(s, width, shapes):
            x0, _, x1, _ = m.bounds
            m = affinity.scale(m, -1, 1, origin=((x0 + x1) / 2, 0))
        out.append(m)
    return out


def hand_free(shapes: Sequence, width: float) -> List:
    """The shapes without the handed symbols: what a mirror comparison should judge."""
    return [s for s in shapes if not has_hand(s, width, shapes)]


def area_of(shapes: Sequence[Polygon]) -> float:
    return float(sum(s.area for s in shapes))


def _half(shapes: Sequence[Polygon], cx: float, left: bool) -> List[Polygon]:
    side = box(-1e6, -1e6, cx, 1e6) if left else box(cx, -1e6, 1e6, 1e6)
    return [q for s in shapes for q in polygons(s.intersection(side))]


def _is_glyph(shape: Polygon, cx: float, width: float) -> bool:
    """An asymmetric shape on the centre line (an Om, a swastika): its own design, so it must not be mirrored."""
    if abs(shape.centroid.x - cx) > GLYPH_ZONE_FRACTION * width:
        return False
    x0, _, x1, _ = shape.bounds
    if shape.area < (GLYPH_MIN_SIZE_FRACTION * width) ** 2:
        return False
    if x1 - x0 > GLYPH_MAX_WIDTH_FRACTION * width or shape.area < GLYPH_MIN_SOLIDITY * shape.convex_hull.area:
        return False
    union = shape.union(mirror(shape, cx)).area
    return union > 0 and shape.intersection(mirror(shape, cx)).area / union < GLYPH_MIN_SELF_IOU


def mirror_on_axis(shapes: Sequence[Polygon], cx: float, width: Optional[float] = None,
                   protect: Optional[Polygon] = None) -> List[Polygon]:
    """Shapes on the centre line: keep the better-seen half and mirror it, so the two sides match exactly.
    Glyphs near the centre line (given `width`), and any shape centred inside `protect` (the region a known glyph such
    as an Om occupies), are left exactly as they are."""
    glyphs = [q for q in shapes if (width is not None and _is_glyph(q, cx, width))
              or (protect is not None and protect.contains(q.centroid))]
    rest = [q for q in shapes if all(q is not g for g in glyphs)]
    left, right = _half(rest, cx, True), _half(rest, cx, False)
    source = left if area_of(left) >= area_of(right) else [mirror(q, cx) for q in right]
    return glyphs + polygons(unary_union(source + [mirror(q, cx) for q in source]))


def mirror_outline(outline: Polygon, cx: float) -> Polygon:
    merged = mirror_on_axis([outline], cx)
    return max(merged, key=lambda q: q.area) if merged else outline


AXIS_SEARCH_FRACTION = 0.03     # of the width: how far the photo's own symmetry axis may sit from the design's centre line
AXIS_MIN_GAIN = 0.05            # the mirror overlap must improve at least this much to justify moving the pattern


def axis_offset(shapes: Sequence[Polygon], cx: float, width: float, step: float = 0.5) -> float:
    """How far (mm, + = right) the pattern's own mirror axis lies from the centre line `cx`.

    The photo is registered onto the design by the fitted frame, which is a percent or so off the true symmetry axis;
    patterns then look "asymmetric" by that offset and get wrongly kept as glyphs. The axis is the shift of the whole
    pattern that maximises its overlap with its own mirror image. 0.0 when no shift clearly helps."""
    if not shapes:
        return 0.0
    whole = unary_union(list(shapes))
    if whole.is_empty:
        return 0.0

    def overlap(delta: float) -> float:
        moved = affinity.translate(whole, -delta, 0)
        twin = mirror(moved, cx)
        union = moved.union(twin).area
        return moved.intersection(twin).area / union if union else 0.0

    reach = AXIS_SEARCH_FRACTION * width
    steps = [k * step for k in range(-int(reach / step), int(reach / step) + 1)]
    best = max(steps, key=lambda d: (overlap(d), -abs(d)))
    return best if overlap(best) - overlap(0.0) >= AXIS_MIN_GAIN else 0.0
