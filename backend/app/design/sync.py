"""Bring the parametric design in line with the parts the user corrected in the part editor.

The design's boards (pillars, drawers, shelves) come from DesignParams, not from the traced parts, so adding or fixing a
pillar in the editor changed nothing in the 3D model. This reads what the corrected parts say about those counts and
widths, and returns updated parameters plus a short description of each change. Only what the parts show clearly is
changed: nothing is invented when a part type is absent."""
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..pipeline.calibration import PixelToMM
from ..schemas import DesignParams, DetectedPart

MIN_PILLAR_HEIGHT = 0.25   # of the mandir's height
ROW_TOL = 0.5              # drawers whose centres differ by less than this (of a drawer's height) are in one row


def apply_valid(params: DesignParams, changes: dict, notes: Optional[List[str]] = None) -> Tuple[DesignParams, dict]:
    """Apply parameter changes through the model's own validation, dropping any change that makes the design invalid
    (pillars wider than the cabinet leaves for the back panel ...). `model_copy(update=...)` skips validation and once wrote a
    design that could not be loaded again. Returns (params, the changes that were kept)."""
    kept: dict = {}
    out = params
    for key, value in changes.items():
        try:
            out = DesignParams.model_validate({**out.model_dump(), key: value})
            kept[key] = value
        except ValueError:
            if notes is not None:
                notes.append(f"{key} → {value} would make the design invalid and was not applied")
    return out, kept


def _box_mm(part: DetectedPart, cal: PixelToMM) -> Tuple[float, float, float, float]:
    pts = cal.points(part.polygon_px)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _rows(boxes: Sequence[Tuple[float, float, float, float]]) -> List[List[Tuple[float, float, float, float]]]:
    rows: List[List[Tuple[float, float, float, float]]] = []
    for b in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        cy, h = (b[1] + b[3]) / 2, b[3] - b[1]
        for r in rows:
            ry = np.mean([(q[1] + q[3]) / 2 for q in r])
            if abs(cy - ry) < ROW_TOL * max(h, 1):
                r.append(b)
                break
        else:
            rows.append([b])
    return rows


def params_from_parts(params: DesignParams, parts: Sequence[DetectedPart], cal: PixelToMM) -> Tuple[DesignParams, List[str]]:
    """(updated parameters, what changed). The input is not modified."""
    changes: dict = {}
    notes: List[str] = []
    W, H = params.width_mm, params.height_mm
    # Only types the user has touched are read: the parser's own labels are what the geometric fit already weighed (and on a
    # cabinet it labels doors as pillars), so they must not overrule it.
    touched = {p.label.value for p in parts if p.source == "user"}
    by = lambda label: [_box_mm(p, cal) for p in parts if p.label.value == label and label in touched]  # noqa: E731

    pillars = [b for b in by("pillar") if (b[3] - b[1]) >= MIN_PILLAR_HEIGHT * H]
    if len(pillars) >= 2:
        pillars.sort(key=lambda b: b[0])
        outer = [pillars[0], pillars[-1]]
        width = round(float(np.mean([b[2] - b[0] for b in outer])), 1)
        if params.style != "cabinet" and 20 <= width <= 0.12 * W and abs(width - params.pillar_mm) > 2:
            changes["pillar_mm"] = width
            notes.append(f"outer pillar width {params.pillar_mm:g} → {width:g} mm")
        inner = pillars[1:-1]
        if inner:
            iw = round(float(np.median([b[2] - b[0] for b in inner])), 1)
            if 10 <= iw <= 0.2 * W and abs(iw - params.mullion_mm) > 2:
                changes["mullion_mm"] = iw
                notes.append(f"inner pillar width {params.mullion_mm:g} → {iw:g} mm")

    drawers = by("drawer_front")
    if drawers:
        rows = _rows(drawers)
        across = max(len(r) for r in rows)
        down = len(rows)
        if 0 <= across <= 8 and across != params.drawers_across:
            changes["drawers_across"] = across
            notes.append(f"drawers across {params.drawers_across} → {across}")
        if 1 <= down <= 6 and down != params.drawers_down:
            changes["drawers_down"] = down
            notes.append(f"drawers down {params.drawers_down} → {down}")

    shelves = [b for b in by("shelf")]
    if shelves:
        mid = float(np.mean([(b[0] + b[2]) / 2 for b in shelves + pillars])) if pillars else W / 2
        per_bay = max(1, round(len([b for b in shelves if (b[0] + b[2]) / 2 < mid]) or len(shelves) / 2))
        per_bay = min(per_bay, 10)
        if per_bay != params.shelves:
            changes["shelves"] = per_bay
            notes.append(f"shelves per bay {params.shelves} → {per_bay}")

    if not changes:
        return params, notes
    out, kept = apply_valid(params, changes, notes)
    notes = [n for n in notes if not any(n.startswith(label) and key not in kept for key, label in (("pillar_mm", "outer pillar"), ("mullion_mm", "inner pillar"), ("drawers_across", "drawers across"), ("drawers_down", "drawers down"), ("shelves", "shelves")))]
    return out, notes


CROWN_ZONE_MIN = 0.08       # of the height: less room above the pillars than this is no crown
CANOPY_SHARE = 0.4          # of that room: the cornice / canopy slab; the rest is the crown the photo's silhouette fills in
MIN_PILLAR_TOP_HEIGHT = 0.25


def reserve_crown_space(params: DesignParams, parts: Sequence[DetectedPart], cal: PixelToMM) -> Tuple[DesignParams, Optional[str]]:
    """Leave room above the body for the crown and canopy the photo shows.

    The structure fit can read the body correctly and still return no canopy, valance or crown tiers (an ornate carved
    crown has none of the long straight edges it looks for). The pillars and back panel then run up to the top edge and
    the traced crown has nowhere to sit. The traced pillar parts say where the body really ends: everything above their
    tops is canopy and crown. Applied only when the stack above the body is empty."""
    if params.canopy_mm or params.valance != "none" or params.crown_tiers or params.shikhar != "none":
        return params, None
    tops = [_box_mm(p, cal)[3] for p in parts if p.label.value == "pillar" and (_box_mm(p, cal)[3] - _box_mm(p, cal)[1]) >= MIN_PILLAR_TOP_HEIGHT * params.height_mm]
    if not tops:
        return params, None
    room = params.height_mm - float(np.median(tops))
    if room < CROWN_ZONE_MIN * params.height_mm or room > 0.5 * params.height_mm:
        return params, None
    canopy = round(CANOPY_SHARE * room, 1)
    crown = round(room - canopy, 1)
    out, kept = apply_valid(params, dict(canopy_mm=canopy, crown_tiers=1, tier_mm=crown, tier_step_mm=0.0, finials=False))
    if len(kept) < 5:
        return params, None   # the reserved heights do not fit this design: leave the fit as it was
    return out, f"canopy {canopy:g} mm + crown {crown:g} mm reserved above the pillars"
