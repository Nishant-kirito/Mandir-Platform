"""Left/right symmetry of a finished design: measure it, and force it.

The mandir is mirror-symmetric, so every front component is either one of a mirrored pair or sits on the centre line.
`design_symmetry` scores that (1.0 = exact mirror). `enforce_symmetry` makes it exact as the last step of the design,
whatever the earlier stages did: for a pair the better-detailed side is kept and the other becomes its mirror image;
on the centre line each half is replaced by the mirror of the better-seen one (asymmetric glyphs such as an Om excepted).
A component that is off-axis and has no twin cannot be symmetric: it is reported, never silently changed.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from shapely.geometry import Polygon
from shapely.ops import unary_union

from .hybrid_symmetry import hand_free, mirror, mirror_on_axis, mirror_outline, mirror_shapes
from .template import Component, Design

AXIS_TOL = 0.03          # of the width: a component this close to the centre line is on it
TWIN_POSITION_TOL = 0.03
TWIN_AREA_TOL = 0.2


@dataclass
class Audit:
    score: float                       # area-weighted mean over the front components, 1.0 = exact mirror
    per_component: Dict[str, float]
    unpaired: List[str]                # off-axis components with no mirror twin


def _ink(c: Component, width: float, pair: bool = True) -> Polygon:
    pair = pair and not _composed(c)
    """What is physically there: the board minus cut-throughs (handed symbols excepted), plus nothing for pockets (they are in `_detail`)."""
    geom = c.outline
    holes = hand_free(c.holes, width) if pair else list(c.holes)
    if holes:
        geom = geom.difference(unary_union(holes))
    return geom


def _detail(c: Component, width: float, pair: bool = False):
    pair = pair and not _composed(c)
    if not (c.holes or c.carving):
        return None
    shapes = [*hand_free(c.holes, width), *hand_free(c.carving, width)] if pair else [*c.holes, *c.carving]   # twin boards: handed symbols are moved, not flipped
    if not shapes:
        return None
    geom = unary_union(shapes)
    return geom.difference(c.protect) if c.protect is not None else geom   # an Om is meant to be asymmetric


def _iou(a, b) -> float:
    if a is None and b is None:
        return 1.0
    if a is None or b is None or a.is_empty or b.is_empty:
        return 0.0
    union = a.union(b).area
    return a.intersection(b).area / union if union else 1.0


def _front(design: Design) -> List[Component]:
    return [c for c in design.components if c.view == "front" and c.cut and not c.asymmetric]


def _twin(c: Component, others: Sequence[Component], cx: float, width: float) -> Optional[Component]:
    mx, my = 2 * cx - c.outline.centroid.x, c.outline.centroid.y
    for d in others:
        if (d.key != c.key and abs(d.outline.centroid.x - mx) <= TWIN_POSITION_TOL * width
                and abs(d.outline.centroid.y - my) <= TWIN_POSITION_TOL * width
                and abs(d.outline.area - c.outline.area) <= TWIN_AREA_TOL * c.outline.area):
            return d
    return None


def _on_axis(c: Component, cx: float, width: float) -> bool:
    return abs(c.outline.centroid.x - cx) <= AXIS_TOL * width


def _self_score(c: Component, cx: float) -> float:
    w = 2 * cx
    d = _detail(c, w)
    return min(_iou(_ink(c, w, False), mirror(_ink(c, w, False), cx)), _iou(d, mirror(d, cx) if d is not None else None))


def design_symmetry(design: Design) -> Audit:
    cx, width = design.params.width_mm / 2, design.params.width_mm
    comps = _front(design)
    scores: Dict[str, float] = {}
    unpaired: List[str] = []
    for c in comps:
        if _on_axis(c, cx, width):
            scores[c.key] = _self_score(c, cx)
            continue
        twin = _twin(c, comps, cx, width)
        if twin is None:
            unpaired.append(c.key)
            continue
        dc, dt = _detail(c, width, True), _detail(twin, width, True)
        scores[c.key] = min(_iou(_ink(c, width), mirror(_ink(twin, width), cx)), _iou(dc, mirror(dt, cx) if dt is not None else None))
    weights = {c.key: c.outline.area for c in comps}
    total = sum(weights[k] for k in scores)
    score = sum(scores[k] * weights[k] for k in scores) / total if total else 1.0
    return Audit(score, scores, unpaired)


def _detail_area(c: Component) -> float:
    return sum(q.area for q in (*c.holes, *c.carving))


def _composed(c: Component) -> bool:
    """Carries a clean library pattern (stamps): its shapes mirror exactly, whatever their shape. The handed-symbol rule is for
    traced glyphs (an Om blob) only."""
    return any(q.startswith("stamp:") for q in c.provenance)


def _copy_mirrored(src: Component, dst: Component, cx: float, width: float) -> None:
    dst.outline = mirror(src.outline, cx)
    if _composed(src):
        dst.holes = [mirror(h, cx) for h in src.holes]
        dst.carving = [mirror(q, cx) for q in src.carving]
        return
    dst.holes = mirror_shapes(src.holes, cx, width)      # a traced Om is moved across, never flipped
    dst.carving = mirror_shapes(src.carving, cx, width)


def enforce_symmetry(design: Design) -> Tuple[Design, Audit]:
    """Make every front component an exact mirror image. Returns the design (components changed in place) and the audit
    of the result."""
    cx, width = design.params.width_mm / 2, design.params.width_mm
    comps = _front(design)
    done = set()
    for c in comps:
        if c.key in done:
            continue
        if _on_axis(c, cx, width):
            c.outline = mirror_outline(c.outline, cx)
            c.holes = mirror_on_axis(c.holes, cx, width, c.protect)
            c.carving = mirror_on_axis(c.carving, cx, width, c.protect)
            done.add(c.key)
            continue
        twin = _twin(c, [d for d in comps if d.key not in done], cx, width)
        if twin is None:
            continue
        # the side with more cut detail is the better-seen one; ties go to the left component
        src, dst = (c, twin) if (_detail_area(c), -c.outline.centroid.x) >= (_detail_area(twin), -twin.outline.centroid.x) else (twin, c)
        _copy_mirrored(src, dst, cx, width)
        done |= {c.key, twin.key}
    return design, design_symmetry(design)
