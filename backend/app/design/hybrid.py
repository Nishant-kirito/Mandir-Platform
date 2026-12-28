"""Hybrid design: the parametric skeleton (counts, board layout, mirror symmetry) plus what the photo actually shows.

The template can only express boards, a preset crown and library motifs, so on its own it drops the crown's real
silhouette and the inlaid / carved patterns. The photo trace found them; this module puts them onto the design,
following how a Corian workshop builds a mandir:

- crown      the silhouette above the cornice replaces the preset tiers / shikhar / kalash
- carving    inlay and carved patterns become filled CNC pockets (later filled with coloured resin), on front boards only
- add-ons    figures that need casting or a 3D print (peacocks, elephants, bells) and the pillars (cast capitals, built-up
             fluted columns) are not CNC-cut from sheet: they are drawn for reference but flagged as add-on modules
- skipped    deities are left out altogether

Everything added is mirrored about the centre line, so the design is symmetric left to right by construction.
"""
import logging
import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from ..pipeline.calibration import PixelToMM
from ..pipeline.geometry import largest_polygon
from ..pipeline.regularize import smooth_jaali
from ..pipeline.vectorize import board_pockets
from ..schemas import DesignParams, Detection, Motif, PartLabel, Pattern
from . import compose
from .jaali_tile import tile_strip
from .hybrid_symmetry import mirror_shapes, axis_offset, area_of as _area, mirror as _mirror, mirror_on_axis as _mirror_on_axis, mirror_outline as _mirror_outline
from . import library
from .motifs import bridge, place, polygons
from .patterns import mandala
from .depths import apply_depth_overrides
from .inlay import read_inlay
from .symmetry_audit import enforce_symmetry
from .template import BRIDGE_MM, Component, Design

log = logging.getLogger(__name__)

CROWN_ROLES = frozenset({"tier", "shikhar", "finial", "kalash"})
ADDON_BOARD_ROLES = frozenset({"pillar", "mullion"})        # cast capitals + built-up fluted columns: not cut from sheet
CARVE_ROLES = frozenset({"drawer", "valance", "crown_traced", "back"})  # front boards the photo shows head-on
MIN_CROWN_FRACTION = 0.04       # of the overall height: a crown shallower than this is just the cornice
MIN_ORNAMENT_MM2 = 600.0
MIN_CARVING_MM2 = 60.0          # ~ an 8 x 8 mm pocket: smaller is speckle, not something a V-bit can cut cleanly
MAX_CARVING = 2000
SELF_OUTLINE_FRACTION = 0.3     # a pocket this large is the board's own edge or a shading step, not carving
TWIN_MIN_IOU = 0.25             # a figure needs a mirror twin (or sit on the axis): props at one side are not part of the mandir
ON_AXIS_FRACTION = 0.03         # of the width
SPIRE_ALLOWANCE = 0.04          # of the frame height: a finial or spire may stand above the measured frame
CORNICE_WIDTH_FRACTION = 0.96   # the cornice is the first row from the top this close to the widest part of the mandir
ADDON_KIND = "addon"
MAX_REFERENCE_FRACTION = 0.12      # of the mandir frame: a larger "opening" is the lit recess, not a niche
FIGURE_MAX_WIDTH_FRACTION = 0.45   # of the mandir's width: a wider 'figure' is really a band


# ---- symmetry (helpers live in hybrid_symmetry; kept under their old names here)

# ---- crown

def _frame_silhouette(detection: Detection, frame_px: Tuple[float, float, float, float]) -> Optional[Polygon]:
    """The silhouette restricted to the mandir's own frame: a lamp beside it or the wall arch above it are not crown."""
    sil = Polygon(detection.silhouette_px).buffer(0)
    x0, y0, x1, y1 = frame_px
    clipped = largest_polygon(sil.intersection(box(x0, y0 - SPIRE_ALLOWANCE * (y1 - y0), x1, y1))) if not sil.is_empty else None
    return clipped


def _cornice_row(sil: Polygon, shape: Tuple[int, int]) -> Optional[int]:
    """Photo row where the cornice begins: the first row, from the top, nearly as wide as the mandir's widest row."""
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(np.array(sil.exterior.coords)).astype(np.int32)], 1)
    rows = np.flatnonzero(mask.any(1))
    if len(rows) < 20:
        return None
    widths = np.array([np.ptp(np.flatnonzero(mask[r])) if mask[r].any() else 0 for r in range(shape[0])], float)
    top, bottom = rows[0], rows[-1]
    upper = widths[top: top + int(0.6 * (bottom - top))]
    if not len(upper) or upper.max() <= 0:
        return None
    hit = np.flatnonzero(upper >= CORNICE_WIDTH_FRACTION * upper.max())
    return int(top + hit[0]) if len(hit) else None


def _crown(design: Design, detection: Detection, cal: PixelToMM, frame: Polygon):
    """The silhouette above the cornice, mirrored, scaled to fill the space the design leaves above its canopy.

    The design's board stack and the photo disagree by a few percent in height, so the crown is anchored at both
    ends (the cornice at the canopy top, the finial at the overall height) instead of using one global scale.
    Returns (component, photo-pixel outline, pixel -> mm mapping) or None."""
    p = design.params
    if not detection.silhouette_px:
        return None
    sil = _frame_silhouette(detection, cal.subject)
    tops = [c.outline.bounds[3] for c in design.components if c.view == "front" and c.role in ("canopy", "pillar", "valance", "back")]
    row = _cornice_row(sil, (detection.image_height, detection.image_width)) if sil is not None else None
    if not tops or row is None:
        return None
    y_base = max(tops)
    top_px = sil.bounds[1]
    if row - top_px < 10 or p.height_mm - y_base < MIN_CROWN_FRACTION * p.height_mm:
        return None
    k = (p.height_mm - y_base) / (row - top_px)
    to_mm = lambda x, y: ((x - cal.subject[0]) * cal.sx, y_base + (row - y) * k)  # noqa: E731
    above = [(x, min(y, row)) for x, y in sil.exterior.coords]  # everything below the cornice flattened onto its row
    crown = largest_polygon(Polygon([to_mm(x, y) for x, y in above]).intersection(frame))
    if crown is None:
        return None
    crown = _mirror_outline(crown.simplify(0.5), p.width_mm / 2)
    comp = Component("crown_traced", "Crown (traced from photo)", "crown_traced", PartLabel.crown, "front", crown,
                     z_mm=0.0, depth_mm=p.thickness_mm)
    return comp, Polygon(above), to_mm


# ---- add-on figures (cast resin / 3D print)

def _mm_polygon(points: Sequence[Sequence[float]], cal: PixelToMM, frame: Polygon, simplify: float) -> Optional[Polygon]:
    if len(points) < 3:
        return None
    poly = largest_polygon(Polygon(cal.points(points)))
    poly = largest_polygon(poly.intersection(frame)) if poly is not None else None
    poly = poly.simplify(simplify) if poly is not None else None
    return poly if isinstance(poly, Polygon) and not poly.is_empty and poly.area > 0 else None


def _iou(a: Polygon, b: Polygon) -> float:
    union = a.union(b).area
    return a.intersection(b).area / union if union else 0.0


def _figures(detection: Detection, cal: PixelToMM, frame: Polygon, p: DesignParams, boards: Sequence[Component] = ()) -> List[Polygon]:
    """Detected figures (peacocks, elephants, bells ...) that belong to the mandir: each needs a mirror twin or must sit
    on the centre line, so a lamp or vase standing beside the mandir is not mistaken for part of it. Pairs are made
    exact mirrors of the better-seen one."""
    cx = p.width_mm / 2
    found = [_mm_polygon(part.polygon_px, cal, frame, 0.8) for part in detection.parts if part.label == PartLabel.ornament]
    found = [f for f in found if f is not None and f.area >= MIN_ORNAMENT_MM2]
    back = next((c.outline for c in boards if c.key == "back"), None)
    pillars = [c.outline for c in boards if c.role in ADDON_BOARD_ROLES]
    crowns = [c.outline for c in boards if c.role == "crown_traced"]

    def is_pattern(f: Polygon) -> bool:
        """A mandala or medallion on the back panel, or an inlay strip down a pillar: pattern, not a cast figure."""
        x0, y0, x1, y1 = f.bounds
        if back is not None and back.contains(f.centroid):
            return True
        if x1 - x0 > FIGURE_MAX_WIDTH_FRACTION * p.width_mm:
            return True   # a figure is never most of the mandir's width: that is a band (the crown or valance) with its own decoration
        if any(q.contains(f.centroid) and f.area >= 0.5 * q.area for q in crowns):
            return True   # ...and it cannot be the crown board itself, whose lettering, elephants and kalash are carving
        return (y1 - y0) >= 2.5 * (x1 - x0) and any(q.intersection(f).area >= 0.6 * f.area for q in pillars)

    found = [f for f in found if not is_pattern(f)]
    used, out = set(), []
    for i, a in enumerate(found):
        if i in used:
            continue
        if abs(a.centroid.x - cx) <= ON_AXIS_FRACTION * p.width_mm:
            used.add(i)
            out += _mirror_on_axis([a], cx)
            continue
        j = max((j for j in range(len(found)) if j != i and j not in used), key=lambda j: _iou(_mirror(a, cx), found[j]), default=None)
        if j is None or _iou(_mirror(a, cx), found[j]) < TWIN_MIN_IOU:
            continue  # no twin: not part of the mandir
        used |= {i, j}
        best = a if a.area >= found[j].area else found[j]
        left = best if best.centroid.x < cx else _mirror(best, cx)
        out += [left, _mirror(left, cx)]
    return out


# ---- carving pockets

def _px_mask(shape: Tuple[int, int], ring_px: Sequence[Tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(np.array(ring_px)).astype(np.int32)], 1)
    return mask.astype(bool)


def _pockets_mm(image: np.ndarray, board_px: np.ndarray, to_mm) -> List[Polygon]:
    """The photo's pattern on one board as filled mm polygons (islands kept), smoothed and clean enough for a V-bit."""
    out = []
    for shell, holes in board_pockets(image, board_px):
        try:
            poly = Polygon([to_mm(x, y) for x, y in smooth_jaali(shell)], [[to_mm(x, y) for x, y in smooth_jaali(h)] for h in holes])
        except ValueError:
            continue
        poly = largest_polygon(poly.buffer(0))
        if poly is not None and poly.area >= MIN_CARVING_MM2:
            out.append(poly)
    out.sort(key=lambda q: q.area, reverse=True)
    return out[:MAX_CARVING]


def _library_back(board: Component, shapes: List[Polygon]) -> List[Polygon]:
    """Swap the pattern traced from the photo for the workshop library's panel when one clearly matches it."""
    try:
        match = library.match_back_panel(board.outline.bounds, shapes)
        if match is None:
            return shapes
        log.info("back panel matched library design %s (score %.2f, runner-up %.2f)", match.entry.id, match.score, match.runner_up)
        placed = library.place(match.entry, board.outline.bounds, board.outline.buffer(-1.0))
        return placed or shapes
    except Exception:
        log.exception("library match failed; keeping the traced pattern")
        return shapes


DEFAULT_MEDALLION = (0.5, 0.52, 0.2)   # centre x, y and disc radius (fractions of the board) when the photo shows an Om with petals but the fit found no disc
MEDALLION_OM_FRACTION = 0.75   # of the medallion radius: the disc kept exactly as built (the Om)
MEDALLION_MAX_FRACTION = 0.48  # of the board's shorter side: the petal ring never reaches past this radius
MEDALLION_SEARCH = 2.4         # traced shapes within this many medallion radii are the petal ring being replaced


def _construct_medallion(board: Component, shapes: List[Polygon], p: DesignParams) -> List[Polygon]:
    """The mandala at the centre of a back panel, built rather than traced.

    A 1000 px photo cannot give a clean Om or an even ring of petals, and mirroring a traced Om cuts it in half. So the
    medallion the fit found is rebuilt: the Om from the motif library at its true orientation (never mirrored), and rings
    of lotus petals around it sized to the traced ring. Everything outside the medallion stays as traced."""
    med = p.back.medallion or (DEFAULT_MEDALLION if p.back.pattern == Pattern.mandala else None)   # "mandala with an Om" is evidence enough
    if med is None or p.back.motif == Motif.none:
        return shapes
    bx0, by0, bx1, by1 = board.outline.bounds
    w, h = bx1 - bx0, by1 - by0
    mx, my, mr = med
    r = mr * min(w, h)
    centre = Point(bx0 + mx * w, by0 + my * h)
    near = [s for s in shapes if s.centroid.distance(centre) <= MEDALLION_SEARCH * r]
    traced_out = max((max(Point(x, y).distance(centre) for x, y in s.exterior.coords) for s in near), default=2.0 * r)
    r_out = float(min(max(traced_out, 1.5 * r), MEDALLION_MAX_FRACTION * min(w, h)))
    bar = p.back.web_mm or 6.0
    r_in = MEDALLION_OM_FRACTION * r + bar
    ring = compose.medallion_ring(centre, r_out, near)    # a floral ring from the library, matched to what the photo shows
    if ring is not None:
        opening = ring[2]
        om_side = 1.5 * opening                                                        # the Om fills the ring's opening, never more
        om = place(p.back.motif, centre.x, centre.y, om_side, om_side)
        petals = [g for q in ring[1] for g in polygons(q.intersection(board.outline.buffer(-2.0))) if g.area > 4.0]
        petals = bridge(petals, BRIDGE_MM)   # a ring cut through leaves its centre (with the Om) as an island: tie it to the board
        board.provenance.append(f"stamp:{ring[0].id}")
        protect_r = 0.8 * opening
    else:
        om_side = 1.1 * r
        om = place(p.back.motif, centre.x, centre.y, om_side, om_side)
        petals = [q for q in mandala(centre.x, centre.y, r_out, r_in, bar) if board.outline.buffer(-2.0).contains(q)]
        protect_r = MEDALLION_OM_FRACTION * r + bar / 2
    rest = [s for s in shapes if s.centroid.distance(centre) > r_out + bar]
    board.protect = centre.buffer(protect_r, 64)
    board.provenance.append(f"om:{centre.x:.2f},{centre.y:.2f},{om_side:.2f}")   # where the library Om went (the regression gate reads it)
    return rest + om + petals


SPECK_FRACTION = 0.0015     # of the board's area: a traced shape smaller than this is a speck unless it belongs to a repeat
REPEAT_MIN = 6              # this many shapes of near-equal size are a deliberate repeat (jaali apertures, inlay dots), not noise
REPEAT_TOLERANCE = 0.15


def _drop_specks(shapes: List[Polygon], board_area: float) -> List[Polygon]:
    """Clear tracing noise: small shapes that are not part of a uniform repeat. A real jaali is many equal apertures, so
    those stay however small; scattered irregular specks go."""
    limit = SPECK_FRACTION * board_area
    small = [s for s in shapes if s.area < limit]
    if not small:
        return shapes
    buckets: dict = {}
    for s in small:
        buckets.setdefault(round(math.log(max(s.area, 1.0)) / math.log(1 + REPEAT_TOLERANCE)), []).append(s)
    keep = {id(s) for group in buckets.values() if len(group) >= REPEAT_MIN for s in group}
    return [s for s in shapes if s.area >= limit or id(s) in keep]


GLYPH_CENTRE_FRACTION = 0.12   # of the board's width: a traced glyph this close to the axis is the Om, to be swapped for the library's
GLYPH_MAX_SELF_IOU = 0.85      # an Om is lopsided; a centre shape this like its own mirror image is not one
GLYPH_MIN_AREA = 800.0         # mm2: smaller is not a symbol


def _library_om(board: Component, shapes: List[Polygon], p: DesignParams) -> List[Polygon]:
    """Back panel with an Om but no medallion: the central traced glyph is replaced by the library's Om. If no glyph is
    there, nothing is invented."""
    bx0, by0, bx1, by1 = board.outline.bounds
    cx = (bx0 + bx1) / 2
    central = [s for s in shapes if abs(s.centroid.x - cx) <= GLYPH_CENTRE_FRACTION * (bx1 - bx0)
               and by0 + 0.2 * (by1 - by0) <= s.centroid.y <= by0 + 0.8 * (by1 - by0)]
    if not central or sum(s.area for s in central) < GLYPH_MIN_AREA:
        return shapes
    cluster = unary_union(central)
    twin = _mirror(cluster, cx)
    union = cluster.union(twin).area
    if union <= 0 or cluster.intersection(twin).area / union >= GLYPH_MAX_SELF_IOU:
        return shapes   # a symmetric centre shape (a plain lit disc) is a medallion, not a glyph
    gx0, gy0, gx1, gy1 = cluster.bounds
    side = 1.1 * max(gx1 - gx0, gy1 - gy0)
    centre = Point(cx, (gy0 + gy1) / 2)
    board.protect = centre.buffer(0.55 * side * 1.2, 64)
    return [s for s in shapes if all(s is not c for c in central)] + place(Motif.om, centre.x, centre.y, side, side)


TRACED_LABELS = {"panel": PartLabel.panel, "scroll": PartLabel.scroll, "border": PartLabel.border, "valance": PartLabel.valance,
                 "crown": PartLabel.crown, "shelf": PartLabel.shelf}
TRACED_MIN_COVER = 0.5         # a traced part the design already covers this much is represented: no board of its own
TRACED_MIN_MM2 = 2500.0        # smaller is a speck or carving, not a board
TRACED_MAX_FRACTION = 0.25     # of the mandir's frame: a part this big is the body or the back, which the template owns
TRACED_ROLE = "traced"
# Only these boards can stand for a decorative traced part. A plain slab (the back, the canopy, a pillar) lying under an
# ornate scroll does not represent it, however much area it covers.
DECORATIVE_ROLES = frozenset({"crown_traced", "valance", "tier", "shikhar", "finial", "kalash", TRACED_ROLE})
TRACED_ALWAYS = frozenset({"scroll", "valance", "border"})   # these labels are ornament by definition; a plain "panel" needs visible carving
TRACED_MIN_POCKETS = 3
OWNED_MIN_INSIDE = 0.5         # a traced part this much inside the cabinet's boards is carried by them
SNAP_MIN_ASPECT = 3.0          # a strip this much taller than wide is an upright (a mullion, a bay inlay) and runs the slot's full height
SNAP_MIN_INSIDE = 0.6          # of its height must lie within the slot's height for it to belong to the slot
RESERVED_MIN_INSIDE = 0.5      # a traced part this much inside a reserved pillar column is the pillar, not a board


def _snap_to_slot(poly: Polygon, slots: Sequence[Polygon]) -> Tuple[Polygon, bool]:
    """A tall narrow strip stands in a slot of the structure (a bay, the inner posts beside the back panel) and runs its whole
    height, top to bottom: the part's traced outline only says where it is, not how long the board is."""
    x0, y0, x1, y1 = poly.bounds
    if (y1 - y0) < SNAP_MIN_ASPECT * (x1 - x0):
        return poly, False
    slot = next((q for q in slots if q.buffer(2.0).contains(poly.centroid)), None)
    if slot is None:
        return poly, False
    sy0, sy1 = slot.bounds[1], slot.bounds[3]
    inside = max(0.0, min(y1, sy1) - max(y0, sy0))
    if inside < SNAP_MIN_INSIDE * (y1 - y0):
        return poly, False
    sx0, sx1 = slot.bounds[0], slot.bounds[2]
    return box(max(x0, sx0), sy0, min(x1, sx1), sy1), True


def _traced_boards(comps: List[Component], detection: Detection, image: np.ndarray, cal: PixelToMM, p: DesignParams,
                   frame: Polygon, notes: List[str]) -> int:
    """Boards for traced parts the design does not cover.

    The template only has slots for the boards it knows (drawers, pillars, canopy ...). A canopy wing, a pierced valance or a
    scroll band has none, so it was traced well and then lost. Each such part now becomes a board of its own: the part's
    outline (mm, simplified), its carving read from the photo, and the ids of the parts it came from. The part editor's
    label decides what it is; marking it jaali insert cuts it through (see _assign_jaali_parts)."""
    h, w = image.shape[:2]
    decorative = [c.outline for c in comps if c.view == "front" and c.cut and c.role in DECORATIVE_ROLES]
    present = unary_union(decorative) if decorative else Polygon()
    back = next((c.outline for c in comps if c.key == "back"), None)
    pillars = [c.outline for c in comps if c.view == "front" and c.role == "pillar"]
    reserved = unary_union(pillars) if pillars else None   # slots the structure owns before any ornament is placed
    cabinet = [c.outline for c in comps if c.view == "front" and c.role in ("drawer", "counter")]
    owned = unary_union(cabinet) if cabinet else None
    slots = [c.outline for c in comps if c.view == "front" and c.role in ("bay", "mullion", "back")]
    candidates = []
    for part in detection.parts:
        if part.label.value not in TRACED_LABELS:
            continue
        poly = _mm_polygon(part.polygon_px, cal, frame, 0.8)
        if poly is None or poly.area < TRACED_MIN_MM2 or poly.area > TRACED_MAX_FRACTION * frame.area:
            continue
        if reserved is not None and part.source != "user":
            if poly.intersection(reserved).area >= RESERVED_MIN_INSIDE * poly.area:
                continue   # this is the pillar itself (traced and labelled something else): pillars are never cut, never doubled up
            poly = largest_polygon(poly.difference(reserved)) or poly   # structure first: the rest goes round the reserved column
            if poly.area < TRACED_MIN_MM2:
                continue
        if part.source != "user" and owned is not None and poly.intersection(owned).area >= OWNED_MIN_INSIDE * poly.area:   # (a part you labelled is always honoured)
            continue   # the cabinet's drawers and counter are the template's boards: they carry the pattern, no second board floats over them
        poly, snapped = _snap_to_slot(poly, slots)
        if part.label.value == "panel" and back is not None and back.contains(poly.centroid):
            continue   # a panel lying on the back panel (its medallion) is that panel's own artwork, handled with it, never a second board
        candidates.append((poly, part))
    added, covered_by_new = 0, []
    for poly, part in sorted(candidates, key=lambda t: -t[0].area):                    # largest first: its children are then covered
        covered = poly.intersection(present).area / poly.area if not present.is_empty else 0.0
        if covered >= TRACED_MIN_COVER:
            continue
        if covered_by_new and poly.intersection(unary_union(covered_by_new)).area >= TRACED_MIN_COVER * poly.area:
            continue
        key = f"traced_{part.id}"
        comp = Component(key, f"Traced {TRACED_LABELS[part.label.value].value} ({part.id})", TRACED_ROLE, TRACED_LABELS[part.label.value],
                         "front", poly, z_mm=0.0, depth_mm=p.thickness_mm, provenance=[part.id] + (["slot"] if snapped else []))
        pockets = []
        for pocket in _pockets_mm(image, _px_mask((h, w), part.polygon_px), cal.point):
            clipped = largest_polygon(pocket.intersection(poly.buffer(-1.0)))
            if clipped is not None and clipped.area >= MIN_CARVING_MM2 and clipped.area <= SELF_OUTLINE_FRACTION * poly.area:
                pockets.append(clipped)
        if part.label.value not in TRACED_ALWAYS and len(pockets) < TRACED_MIN_POCKETS:
            continue                                   # a plain panel: the template's boards stand for it
        comp.carving = pockets
        comps.append(comp)
        covered_by_new.append(poly)
        added += 1
    # Always symmetric: a traced board off the centre line needs a twin. The photo may show its twin plainly (then it was added
    # too and the audit mirrors the better-detailed one); when only one side qualified, its mirror image is added.
    cx = p.width_mm / 2
    for c in [c for c in comps if c.role == TRACED_ROLE]:
        if abs(c.outline.centroid.x - cx) <= ON_AXIS_FRACTION * p.width_mm:
            continue
        mirrored = _mirror(c.outline, cx)
        if any(o is not c and o.role == TRACED_ROLE and _iou(mirrored, o.outline) >= TWIN_MIN_IOU for o in comps):
            continue
        twin = Component(c.key + "_twin", c.name + " (mirrored)", TRACED_ROLE, c.label, "front", mirrored, z_mm=c.z_mm,
                         depth_mm=c.depth_mm, provenance=list(c.provenance))
        twin.carving = mirror_shapes(c.carving, cx, p.width_mm)   # a traced Om keeps its hand
        twin.holes = mirror_shapes(c.holes, cx, p.width_mm)
        comps.append(twin)
        added += 1
    if added:
        notes.append(f"{added} traced part(s) the template had no board for were added as boards (canopy wings, valance, scroll bands ...).")
    return added


def _assign_jaali_parts(comps: List[Component], image: np.ndarray, cal: PixelToMM, detection: Detection, crown_ctx,
                        notes: List[str]) -> int:
    """Parts labelled jaali insert (auto-detected or marked in the part editor) become through-cuts in the board they lie on.

    The pattern inside each region is read from the photo as lit / open areas, like a back panel's; a board can hold both
    cut-through jaali and surface carving (a crown with a jaali band and carved scrolls). Symmetry is enforced afterwards by
    the audit, which mirrors a board's holes and carving together."""
    h, w = image.shape[:2]
    xa, ya = cal.subject[0], cal.subject[3]
    inverse = lambda xy: (xy[0] / cal.sx + xa, ya - xy[1] / cal.sy)  # noqa: E731
    owners = sorted((c for c in comps if c.view == "front" and c.cut and (c.role in CARVE_ROLES or c.role == TRACED_ROLE)), key=lambda c: c.outline.area)
    done, empty = 0, 0
    # A grouped part (a crown with carving and jaali members) is one board: its jaali members are cut through, the rest is carving.
    candidates = [q for part in detection.parts for q in (part, *(part.members or []))]
    for part in candidates:
        if part.label != PartLabel.jaali_insert:
            continue
        region = _mm_polygon(part.polygon_px, cal, box(-1e6, -1e6, 1e6, 1e6), 0.5)
        if region is None:
            continue
        owner = next((c for c in owners if c.outline.buffer(2.0).contains(region.centroid)), None)
        if owner is None:
            # Lies on no cut board (a screen beside the pillar, in the bay): it is a piece of its own, cut through.
            if region.area < TRACED_MIN_MM2:
                continue
            owner = Component(f"jaali_{part.id}", f"Jaali strip ({part.id})", TRACED_ROLE, PartLabel.jaali_insert, "front",
                              region.simplify(0.8), z_mm=0.0, depth_mm=comps[0].depth_mm if comps else 25.0, provenance=[part.id])
            comps.append(owner)
            owners.append(owner)
            tiled = tile_strip(owner.outline)
            if tiled is not None:   # a strip this narrow cannot show its lattice in a photo: a clean library lattice, flagged as chosen
                entry, cut, bit = tiled
                owner.holes = cut
                owner.provenance.append(f"library:{entry.id}")
                notes.append(f"Jaali strip {part.id}: lattice chosen from the library ({entry.id}), not read from the photo"
                             + ("; its finest openings need a 1.5 mm bit, laser or waterjet." if bit < 3.0 else "."))
                done += 1
                continue
        if owner.key == "back" and (part.source != "user" or owner.holes):
            continue   # the back panel's own lit pattern already covers it
        region_px = _px_mask((h, w), part.polygon_px)
        to_mm = crown_ctx[2] if owner.key == "crown_traced" and crown_ctx is not None else cal.point
        shapes = []
        for poly in _pockets_mm(image, region_px, to_mm):
            clipped = largest_polygon(poly.intersection(owner.outline.buffer(-1.0)))
            if clipped is not None and clipped.area >= MIN_CARVING_MM2:
                shapes.append(clipped)
        if not shapes:
            empty += 1
            continue
        owner.holes = owner.holes + bridge(shapes, BRIDGE_MM)
        cut = unary_union(owner.holes)
        owner.carving = [q for c in owner.carving for q in polygons(c.difference(cut)) if q.area >= MIN_CARVING_MM2]
        done += 1
    if done:
        notes.append(f"{done} jaali region(s) from the traced parts are cut through the board they lie on.")
    if empty:
        notes.append(f"{empty} jaali region(s) had no readable pattern in the photo and were left out: add a close-up of them.")
    return done


def _apply_chosen_back(comps: List[Component], p: DesignParams) -> None:
    """A library panel chosen by the user (params.back_library_id) is cut into the back panel, whatever the photo showed."""
    if not p.back_library_id:
        return
    board = next((c for c in comps if c.key == "back" and c.view == "front"), None)
    entry = library.get(p.back_library_id)
    if board is None or entry is None:
        log.warning("back library design %r not applied (board or entry missing)", p.back_library_id)
        return
    shapes = bridge(library.place(entry, board.outline.bounds, board.outline.buffer(-1.0)), BRIDGE_MM)
    if not shapes:
        return
    if board.label == PartLabel.jaali_insert:
        board.holes, board.carving = shapes, []
    else:
        board.holes, board.carving = [], shapes


ASYMMETRIC_ART_IOU = 0.75     # a back-panel pattern whose own mirror image overlaps it less than this is a single artwork (a feather)
BACK_CLEAR_MARGIN_PX = 6      # pixels kept clear around bells, lamps and lettering that stand in front of the back panel


def _clear_back_region(board_px: np.ndarray, detection: Optional[Detection]) -> np.ndarray:
    """The part of the back board that is really the clear back panel in the photo.

    When the fit could not find the pillars the template back panel spans the whole interior, so extraction picked up the
    pillars, crown, bells and lamps. The traced detection knows better: its back_panel part is the clear lit area, and the
    ornaments inside it (bells, lamps, lettering) are separate objects, not panel pattern. Unchanged without a back_panel."""
    if detection is None:
        return board_px
    h, w = board_px.shape
    panel = np.zeros((h, w), np.uint8)
    for part in detection.parts:
        if part.label.value == "back_panel":
            cv2.fillPoly(panel, [np.round(np.array(part.polygon_px)).astype(np.int32)], 1)
    if not panel.any():
        return board_px
    out = board_px & panel.astype(bool)
    if out.sum() < 0.05 * board_px.sum():
        return board_px
    k = np.ones((2 * BACK_CLEAR_MARGIN_PX + 1,) * 2, np.uint8)
    for part in detection.parts:
        if part.label.value in ("ornament", "opening"):
            blob = np.zeros((h, w), np.uint8)
            cv2.fillPoly(blob, [np.round(np.array(part.polygon_px)).astype(np.int32)], 1)
            out &= ~cv2.dilate(blob, k).astype(bool)
    return out


def _is_asymmetric_art(shapes: Sequence[Polygon], cx: float) -> bool:
    """A single artwork (a peacock feather) is deliberately not mirror-symmetric; a mandala or a vine pair is."""
    if not shapes:
        return False
    whole = unary_union(list(shapes))
    twin = _mirror(whole, cx)
    union = whole.union(twin).area
    return union > 0 and whole.intersection(twin).area / union < ASYMMETRIC_ART_IOU


ART_DOMINANT_SHARE = 0.4      # one shape this share of the pattern's area is the artwork; the rest is accessories and noise
ART_MIN_HOLE_SHARE = 0.02     # interior holes smaller than this share of the artwork are tracing scribble, not design
ART_SMOOTH_MM = 3.0


def _focus_art(shapes: List[Polygon]) -> List[Polygon]:
    """A single artwork on the back panel (a feather): keep its clean outline and its large openings. Small traced
    fragments inside it are scribble from a 1000 px photo, and small shapes elsewhere are bells, lamps or lettering."""
    if not shapes:
        return shapes
    ranked = sorted(shapes, key=lambda q: -q.area)
    main = ranked[0]
    second = ranked[1].area if len(ranked) > 1 else 0.0
    if main.area < ART_DOMINANT_SHARE * sum(q.area for q in shapes) or main.area < 2 * second:
        return shapes   # no single artwork (a mirrored pair of vines is two equal shapes)
    holes = [h for h in main.interiors if Polygon(h).area >= ART_MIN_HOLE_SHARE * main.area]
    clean = Polygon(main.exterior, holes).buffer(ART_SMOOTH_MM, join_style=1).buffer(-ART_SMOOTH_MM, join_style=1).simplify(0.8)
    return [q for q in polygons(clean) if q.area > 0]


APPLIQUE_UP = 3             # the photo crop is upsampled this much before the structure is read
APPLIQUE_SIGMA = 25.0       # px at the upsampled scale: the smooth background the artwork is compared with
APPLIQUE_MIN_DIFF = 10.0    # L* darker than that background: the artwork's own structure (barbs, eye) against a bright halo
APPLIQUE_MIN_PX = 40        # upsampled px: smaller specks are noise
APPLIQUE_CLOSE_MM = 1.5     # gaps narrower than 2x this are closed so barbs join the spine
APPLIQUE_MIN_MM2 = 2000.0
APPLIQUE_MIN_OPENINGS = 4   # an artwork with no internal cut detail (a plain lit disc) is just a backlit opening, not an applied piece
APPLIQUE_PAD = 0.05
APPLIQUE_STANDOFF_MM = 12.0 # the piece stands this far in front of the backlit panel


def _applique_piece(art: Sequence[Polygon], image: np.ndarray, cal: PixelToMM, back: Component, p: DesignParams
                    ) -> Optional[Tuple[Component, int]]:
    """A single intricate artwork on the back panel (the peacock feather) as its own piece: cut from sheet and mounted in
    front of the backlight, which is how it is built. Its structure is read as what is darker than the glow around it, at
    3x resolution, so barbs, curls and the eye with its mandala survive. Returns (component, detached fragments) or None."""
    x0, y0, x1, y1 = unary_union(list(art)).bounds
    pad = APPLIQUE_PAD * max(x1 - x0, y1 - y0)
    xa, ya = cal.subject[0], cal.subject[3]
    to_px = lambda x, y: (x / cal.sx + xa, ya - y / cal.sy)  # noqa: E731
    (pxa, pya), (pxb, pyb) = to_px(x0 - pad, y1 + pad), to_px(x1 + pad, y0 - pad)
    h, w = image.shape[:2]
    X0, X1, Y0, Y1 = max(int(pxa), 0), min(int(pxb), w), max(int(pya), 0), min(int(pyb), h)
    if X1 - X0 < 20 or Y1 - Y0 < 20:
        return None
    up = APPLIQUE_UP
    crop = cv2.resize(image[Y0:Y1, X0:X1], None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    lum = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32), (0, 0), 1.0)
    dark = ((cv2.GaussianBlur(lum, (0, 0), APPLIQUE_SIGMA) - lum) > APPLIQUE_MIN_DIFF).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, hierarchy = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return None
    to_mm = lambda pt: cal.point(X0 + pt[0] / up, Y0 + pt[1] / up)  # noqa: E731
    polys = []
    for i, cnt in enumerate(contours):
        if hierarchy[0][i][3] != -1 or cv2.contourArea(cnt) < APPLIQUE_MIN_PX:
            continue
        holes = [[to_mm(q[0]) for q in c] for j, c in enumerate(contours)
                 if hierarchy[0][j][3] == i and cv2.contourArea(c) >= APPLIQUE_MIN_PX and len(c) >= 3]
        try:
            polys.append(Polygon([to_mm(q[0]) for q in cnt], holes).buffer(0))
        except ValueError:
            continue
    if not polys:
        return None
    r = APPLIQUE_CLOSE_MM
    pieces = sorted(polygons(unary_union(polys).buffer(r).buffer(-r).simplify(0.3)), key=lambda q: -q.area)
    if not pieces or pieces[0].area < APPLIQUE_MIN_MM2:
        return None
    main = pieces[0]
    gaps = [Polygon(i) for i in main.interiors if Polygon(i).area >= 4.0]
    if len(gaps) < APPLIQUE_MIN_OPENINGS:
        return None
    comp = Component("back_feather", "Back artwork (applied piece)", "applique", PartLabel.ornament, "front", Polygon(main.exterior),
                     holes=gaps, z_mm=back.z_mm + p.thickness_mm + APPLIQUE_STANDOFF_MM, depth_mm=p.thickness_mm, asymmetric=True)
    return comp, len(pieces) - 1


def _assign_carving(comps: List[Component], image: np.ndarray, cal: PixelToMM, p: DesignParams, figures: List[Polygon],
                    crown_ctx, detection: Optional[Detection] = None, notes_out: Optional[List[str]] = None) -> int:
    """Pockets are extracted from the photo board by board (the design decides *where* a board is, the photo decides
    *what* is on it), then mirrored. Boards that are skipped or reached only at an angle get none."""
    h, w = image.shape[:2]
    x0, y1 = cal.subject[0], cal.subject[3]
    inverse = lambda xy: (xy[0] / cal.sx + x0, y1 - xy[1] / cal.sy)  # noqa: E731
    owners = sorted((c for c in comps if c.view == "front" and c.cut and c.role in CARVE_ROLES), key=lambda c: c.outline.area)
    keep_out = unary_union([f.buffer(5) for f in figures]) if figures else None
    taken = {}
    for c in owners:
        if c.key == "crown_traced" and crown_ctx is not None:
            board_px, to_mm = _px_mask((h, w), crown_ctx[1].exterior.coords), crown_ctx[2]
        else:
            board_px, to_mm = _px_mask((h, w), [inverse(pt) for pt in c.outline.exterior.coords]), cal.point
            if c.key == "back":
                board_px = _clear_back_region(board_px, detection)
        shapes = []
        for poly in _pockets_mm(image, board_px, to_mm):
            if keep_out is not None and keep_out.contains(poly.centroid):
                continue  # a cast figure, not carving
            if poly.area > SELF_OUTLINE_FRACTION * c.outline.area:
                continue
            if c.holes and c.key != "back" and poly.intersects(unary_union(c.holes)):
                continue  # already cut through here
            clipped = largest_polygon(poly.intersection(c.outline.buffer(-1.0)))
            if clipped is not None:
                shapes.append(clipped)
        if c.key == "back" and shapes:
            shapes = _library_back(c, shapes)
        taken[id(c)] = shapes

    by_key = {c.key: c for c in owners}
    cx, width = p.width_mm / 2, p.width_mm
    delta = axis_offset([s for shapes in taken.values() for s in shapes], cx, width)
    if delta:
        log.info("photo pattern axis is %.1f mm off the centre line; re-centred", delta)
        taken = {k: [affinity.translate(s, -delta, 0) for s in shapes] for k, shapes in taken.items()}
    total, done, asymmetric_art = 0, set(), set()
    applique_notes: List[str] = []
    notes_out = notes_out if notes_out is not None else []
    for c in owners:
        if c.key in done:
            continue
        mx, my = 2 * cx - c.outline.centroid.x, c.outline.centroid.y
        twin = next((
            d for d in owners if d.key != c.key and d.key not in done
            and abs(d.outline.centroid.x - mx) <= ON_AXIS_FRACTION * width and abs(d.outline.centroid.y - my) <= ON_AXIS_FRACTION * width
            and abs(d.outline.area - c.outline.area) <= 0.2 * c.outline.area
        ), None)
        if twin is not None:  # a mirrored pair of boards: the better-seen side is mirrored onto the other
            if c.outline.centroid.x > cx:
                c, twin = twin, c   # work in the left board's frame
            a, b = taken[id(c)], mirror_shapes(taken[id(twin)], cx, width)
            shapes = a if _area(a) >= _area(b) else b
            shapes_for = {c.key: shapes, twin.key: mirror_shapes(shapes, cx, width)}
            done |= {c.key, twin.key}
        elif abs(c.outline.centroid.x - cx) <= ON_AXIS_FRACTION * width:
            art = taken[id(c)]
            if c.key == "back":   # the back panel is one unique piece: it is never mirrored, whatever it shows
                c.asymmetric = True
                wants_medallion = p.back.motif == Motif.om and (p.back.medallion is not None or p.back.pattern == Pattern.mandala)
                if not art and not wants_medallion:
                    done.add(c.key)
                    continue   # nothing reliable traced: the template's own back pattern stays
                has_medallion = p.back.medallion is not None or p.back.motif == Motif.om or p.back.pattern == Pattern.mandala
                built = None if has_medallion else _applique_piece(art, image, cal, c, p)   # a mandala is built below; a lone artwork (feather) is its own piece
                if built is not None:
                    piece, detached = built
                    comps.append(piece)       # the artwork is its own piece; the panel behind it stays plain, backlit
                    c.holes, c.carving, shapes_for = [], [], {}
                    applique_notes.append(f"Back artwork cut as its own applied piece with {len(piece.holes)} openings"
                                          + (f" ({detached} detached fragment(s) left out)" if detached else "")
                                          + "; its finest gaps are narrower than a 3 mm cutter: use a 1.5 mm bit, laser or waterjet.")
                else:
                    shapes_for = {c.key: art if has_medallion else _focus_art(art)}
                    asymmetric_art.add(c.key)
            else:
                shapes_for = {c.key: _mirror_on_axis(art, cx, width) if art else []}
            done.add(c.key)
        else:
            continue  # a lone off-axis board cannot be symmetric: leave it plain
        for key, shapes in shapes_for.items():
            board = by_key[key]
            if not shapes and not (board.key == "back" and p.back.motif == Motif.om and p.back.pattern == Pattern.mandala):
                continue  # nothing reliable was read from the photo: keep what the template has
            shapes = bridge(shapes, BRIDGE_MM)  # islands (an Om's counters) are tied to the board so nothing drops out
            shapes = _drop_specks(shapes, board.outline.area)   # before anything is built: the library's own small parts stay
            medallion_found = p.back.motif == Motif.om and (p.back.medallion is not None or p.back.pattern == Pattern.mandala)   # an Om ringed by petals is in the photo
            if board.key == "back" and (board.label == PartLabel.jaali_insert or medallion_found):
                built = _construct_medallion(board, shapes, p)   # library Om + petal rings, cut through or carved as the board is
                if built is shapes and p.back.motif == Motif.om and board.label == PartLabel.jaali_insert:
                    built = _library_om(board, shapes, p)   # no medallion found: still never trace or mirror an Om
                shapes = built
            board.carving = []  # the photo's own pattern replaces the library motifs
            if board.key == "back" and board.label == PartLabel.jaali_insert:
                board.holes = shapes  # a backlit jaali is cut through where the photo is lit
            else:
                if board.key == "back":
                    board.holes = []
                board.carving = shapes
            if key in asymmetric_art:
                board.protect = unary_union(shapes).convex_hull.buffer(1.0)
            total += len(shapes)
    notes_out.extend(applique_notes)
    return total


CROWN_ZONE_LABELS = frozenset({PartLabel.scroll, PartLabel.panel, PartLabel.border})


def _compose_crown_zones(comps: List[Component], detection: Detection, cal: PixelToMM, frame: Polygon, notes: List[str]) -> int:
    """Zones you marked inside the crown (the carved wings beside the peacocks) get a library stamp chosen by how well it matches the
    photo's carving there, clipped to the crown. The photo's traced pockets inside the zone are replaced; the rest is left alone."""
    crown = next((c for c in comps if c.role == "crown_traced" and c.cut), None)
    if crown is None:
        return 0
    done = 0
    for part in detection.parts:
        if part.source != "user" or part.label not in CROWN_ZONE_LABELS:
            continue
        region = _mm_polygon(part.polygon_px, cal, frame, 0.8)
        if region is None or region.intersection(crown.outline).area < 0.5 * region.area:
            continue
        region = region.intersection(crown.outline.buffer(-2.0))
        traced = [q for q in crown.carving if q.intersects(region)]
        got = compose.fill_by_match(region, traced)
        if got is None:
            continue
        st, shapes = got
        shapes = [g for q in shapes for g in polygons(q.intersection(crown.outline.buffer(-1.5))) if g.area > compose.BIT_MM ** 2]
        if not shapes:
            continue
        crown.carving = [q for q in crown.carving if not region.contains(q.centroid)] + shapes
        crown.provenance.append(f"stamp:{st.id}")
        done += 1
    if done:
        notes.append(f"{done} crown zone(s) you marked carry the nearest-matching library pattern; the exact carving is not read from the photo.")
    return done


COMPOSED_LABELS = frozenset({PartLabel.border, PartLabel.panel, PartLabel.scroll})   # traced boards that are inlaid strips / panels


def _compose_ornament(comps: List[Component], image: np.ndarray, cal: PixelToMM, notes: List[str]) -> List[compose.Zone]:
    """Identify what each board is, then put the library's pattern on it.

    A drawer front or an inlaid border/panel board is *ornate* when the photo shows enough edges on it, and then its traced
    pockets (blobs a 1000 px photo cannot resolve) are replaced by a clean vine run from the stamp library, tiled along the
    board. Plain boards are left plain; the back medallion, jaali strips and the crown are handled by their own steps. Returns
    the zone plan: one entry per board with what it was taken to be."""
    h, w = image.shape[:2]
    x0, y1 = cal.subject[0], cal.subject[3]
    inverse = lambda xy: (xy[0] / cal.sx + x0, y1 - xy[1] / cal.sy)  # noqa: E731
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (3, 3), 0), 40, 110) > 0
    zones: List[compose.Zone] = []
    used = 0
    crown = next((c for c in comps if c.role == "crown_traced"), None)
    for c in comps:
        if c.view != "front" or not c.cut:
            continue
        if c.role == "back":
            zones.append(compose.Zone(c.key, "medallion" if c.protect is not None else "panel", None, "back panel: library Om and floral ring"))
            continue
        if c.key.startswith("jaali_"):
            zones.append(compose.Zone(c.key, "jaali", next((q[8:] for q in c.provenance if q.startswith("library:")), None), "jaali strip"))
            continue
        in_crown = crown is not None and c is not crown and c.outline.intersection(crown.outline).area >= 0.3 * c.outline.area
        composable = (c.role == "drawer" or (c.role == TRACED_ROLE and c.label in COMPOSED_LABELS)) and not in_crown   # crown wings are carved scrolls, never an inlaid strip
        if not composable:
            zones.append(compose.Zone(c.key, "plain" if not (c.holes or c.carving) else "carved", None, c.role))
            continue
        mask = _px_mask((h, w), [inverse(pt) for pt in c.outline.exterior.coords])
        density = float((edges & mask).sum() / max(int(mask.sum()), 1))
        ornate = density >= compose.ORNATE_EDGE_DENSITY or c.label == PartLabel.border or (c.role == TRACED_ROLE and len(c.carving) >= TRACED_MIN_POCKETS)
        if not ornate:   # (a strip stretched to its slot has a diluted density: a border label or traced pockets say it is ornate)
            zones.append(compose.Zone(c.key, "plain", None, f"{c.role}: few photo edges ({density:.2f})"))
            continue
        filled = compose.fill_zone(c.outline, allow_run=("slot" in c.provenance or c.label == PartLabel.border))   # flower columns only for strips in a slot or marked border
        if filled is None:
            zones.append(compose.Zone(c.key, "carved", None, f"{c.role}: ornate ({density:.2f}) but no library pattern fits the cutter; traced pockets kept"))
            continue
        kind, st, shapes, stamp_ids = filled
        inside = c.outline.buffer(-1.5)                                    # on the material: never past the board's real edge
        shapes = [g for q in shapes for g in polygons(q.intersection(inside)) if g.area > compose.BIT_MM ** 2]
        if not shapes:
            zones.append(compose.Zone(c.key, "carved", None, f"{c.role}: ornate ({density:.2f}) but the pattern did not fit inside the board; traced pockets kept"))
            continue
        c.carving = shapes
        c.provenance.append(f"stamp:{stamp_ids}")
        zones.append(compose.Zone(c.key, kind, stamp_ids, f"{c.role}: ornate ({density:.2f})"))
        used += 1
    if used:
        notes.append(f"{used} ornate board(s) (drawer fronts, inlaid strips) carry library vine patterns, tiled; they are engraved pockets for resin fill. "
                     "The pattern is chosen from the library, not read from the photo.")
    return zones


CROWN_OM_MAX_WIDTH = 0.12      # of the design width: the crown's Om medallion is a compact symbol
CROWN_OM_MIN_WIDTH = 0.025


def _library_om_on_crown(crown: Component, p: DesignParams) -> bool:
    """The crown's centre Om (the photo shows one when the tier motif reads as Om) is the library's, upright, and protected from
    the symmetry step: a traced Om blob mirrored about the axis is a meaningless symmetric glyph. The traced pockets of the
    compact cluster nearest the axis are replaced by the library Om at the cluster's size and place. Returns True when swapped."""
    if p.tier.motif != Motif.om or not crown.carving:
        return False
    cx, W = p.width_mm / 2, p.width_mm
    near = [q for q in crown.carving if abs(q.centroid.x - cx) <= 0.06 * W]
    if not near:
        return False
    clusters = polygons(unary_union([q.buffer(6.0) for q in near]))
    best = None
    for cl in clusters:
        members = [q for q in near if cl.contains(q.centroid)]
        x0, y0, x1, y1 = unary_union(members).bounds
        w, h = x1 - x0, y1 - y0
        if not (CROWN_OM_MIN_WIDTH * W <= max(w, h) <= CROWN_OM_MAX_WIDTH * W) or not (0.6 <= w / max(h, 1e-6) <= 1.7):
            continue
        score = sum(q.area for q in members) - abs((x0 + x1) / 2 - cx)
        if best is None or score > best[0]:
            best = (score, members, (x0 + x1) / 2, (y0 + y1) / 2, max(w, h))
    if best is None:
        return False
    _, members, ox, oy, size = best
    side = 1.25 * size
    om = place(Motif.om, cx, oy, side, side)               # on the axis: it is the one central Om
    crown.carving = [q for q in crown.carving if all(q is not m for m in members)] + om
    crown.protect = Point(cx, oy).buffer(0.6 * side, 64)
    crown.provenance.append(f"library-om:{cx:.1f},{oy:.1f},{side:.1f}")
    return True


def figure_kind(poly: Polygon, height_mm: float) -> str:
    """Best guess at what a cast figure is from where it stands: elephants flank the plinth, peacocks perch up on the
    crown or arch, anything else is a generic figure. The type sets the casting price and can be corrected in the quote."""
    x0, y0, x1, y1 = poly.bounds
    cy = poly.centroid.y / max(height_mm, 1.0)
    if cy < 0.28 and (x1 - x0) >= 0.7 * (y1 - y0):
        return "Elephant"
    if cy > 0.55 and (y1 - y0) > (x1 - x0):
        return "Peacock"
    return "Figure"


def dissolve_overlaps(shapes: Sequence[Polygon]) -> List[Polygon]:
    """Merge shapes that overlap so no area is cut or carved twice (a double cut is a real CNC defect: the tool runs the same
    path again). Disjoint shapes, and shapes that merely touch, are returned unchanged."""
    shapes = list(shapes)
    if len(shapes) < 2:
        return shapes
    tree_hits = any(a.intersects(b) and a.intersection(b).area > 0.5 for i, a in enumerate(shapes) for b in shapes[i + 1:])
    if not tree_hits:
        return shapes
    return [q for q in polygons(unary_union(shapes)) if q.area > 0]


def traced_design(design: Design, detection: Optional[Detection], image: Optional[np.ndarray] = None,
                  frame_px: Optional[Tuple[float, float, float, float]] = None) -> Design:
    """The design with the photo's traced content, then the user's per-board depth placement (every path, template-only included).
    No board is left with overlapping cuts or overlapping carving."""
    result = _traced_design(design, detection, image, frame_px)
    for c in result.components:
        if c.view == "front" and c.cut:
            c.holes = dissolve_overlaps(c.holes)
            c.carving = dissolve_overlaps(c.carving)
    return apply_depth_overrides(result)


def _traced_design(design: Design, detection: Optional[Detection], image: Optional[np.ndarray] = None,
                   frame_px: Optional[Tuple[float, float, float, float]] = None) -> Design:
    """The template design with the photo's crown outline and carving pockets added, figures and pillars flagged as
    add-on modules. Without the photo only the crown outline and the flags are added. Falls back to the template if
    anything goes wrong. `frame_px` is the mandir's own frame in the photo (from the design fit); the silhouette's bounding
    box is only a fallback, because a lamp or the wall behind the mandir can stretch it."""
    if detection is None or not detection.subject_bbox_px:
        return design
    try:
        p = design.params
        cal = PixelToMM(tuple(frame_px) if frame_px else tuple(detection.subject_bbox_px), p.width_mm, p.height_mm)
        frame = box(0, 0, p.width_mm, p.height_mm)
        comps = list(design.components)
        addons: List[Tuple[str, str, float, float]] = []
        notes: List[str] = []

        crown_ctx = _crown(design, detection, cal, frame)
        if crown_ctx is not None:
            comps = [c for c in comps if c.role not in CROWN_ROLES]
            comps.append(crown_ctx[0])

        figures = _figures(detection, cal, frame, p, comps)
        for i, poly in enumerate(sorted(figures, key=lambda q: (-round(q.centroid.y / 100), q.centroid.x))):
            x0, y0, x1, y1 = poly.bounds
            kind = figure_kind(poly, p.height_mm)
            comps.append(Component(f"addon_{i + 1}", f"Add-on {kind.lower()} {i + 1}", "addon", PartLabel.ornament, "front", poly, cut=False))
            addons.append((f"{kind} {i + 1} (cast resin / 3D-printed add-on)", ADDON_KIND, round(x1 - x0, 1), round(y1 - y0, 1)))

        for i, part in enumerate(x for x in detection.parts if x.label == PartLabel.opening):
            poly = _mm_polygon(part.polygon_px, cal, frame, 0.8)
            if poly is None or poly.area < MIN_ORNAMENT_MM2 or poly.area > MAX_REFERENCE_FRACTION * frame.area:
                continue   # too small to matter, or the whole lit recess behind everything
            comps.append(Component(f"ref_opening_{i + 1}", f"Opening / deity niche {i + 1}", "reference", PartLabel.opening, "front", poly,
                                   z_mm=-p.depth_mm, cut=False))

        for c in comps:
            if c.role in ADDON_BOARD_ROLES and c.cut:
                c.cut = False
                x0, y0, x1, y1 = c.outline.bounds
                addons.append((f"{c.name} (cast capitals + built-up fluted column)", ADDON_KIND, round(x1 - x0, 1), round(y1 - y0, 1)))

        if image is not None:
            _assign_carving(comps, image, cal, p, figures, crown_ctx, detection, notes)
        if image is not None:
            _traced_boards(comps, detection, image, cal, p, frame, notes)
            _assign_jaali_parts(comps, image, cal, detection, crown_ctx, notes)
        _apply_chosen_back(comps, p)
        crown_board = next((c for c in comps if c.role == "crown_traced" and c.cut), None)
        if crown_board is not None and _library_om_on_crown(crown_board, p):
            notes.append("The crown's centre Om is the library's, upright and not mirrored.")
        if image is not None:
            _compose_crown_zones(comps, detection, cal, frame, notes)
        zones = _compose_ornament(comps, image, cal, notes) if image is not None else []
        if addons:
            notes.append(f"{len(addons)} add-on module(s) listed in the cut list are cast resin / 3D-printed / built up, not CNC-cut from sheet.")
        notes.append("Deities are not modelled.")
        result, audit = enforce_symmetry(Design(design.params, comps, design.dims, addons, notes))
        result.zones = zones
        if image is not None:
            result.inlay = read_inlay(result.components, image, cal)
            resin = [g for g in result.inlay if g.resin]
            if resin:
                notes.append("Coloured inlay (CNC pockets filled with resin): " + ", ".join(f"{g.name} ×{g.pockets}" for g in resin) + ".")
        if audit.unpaired:
            notes.append("Not mirrored (no twin found): " + ", ".join(sorted(audit.unpaired)))
        log.info("symmetry after enforcement %.3f, unpaired %s, below 0.95: %s", audit.score, audit.unpaired,
                 {k: round(v, 2) for k, v in audit.per_component.items() if v < 0.95})
        return result
    except Exception:
        log.exception("could not add the traced crown and carving; using the template design")
        return design
