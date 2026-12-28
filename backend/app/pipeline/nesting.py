"""Flat cut pieces (what actually goes on the CNC bed), sheet nesting, CNC readiness checks and quoting."""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from shapely import affinity
from shapely.geometry import Polygon, box

from ..schemas import MandirParameters
from .geometry import largest_polygon
from .types import Part

# Horizontal boards appear in the front photo only as their front edge; their real size is width x depth.
SHELF_DEPTH_FRACTION = 0.6
HORIZONTAL_DEPTH_FRACTION = {"shelf": SHELF_DEPTH_FRACTION, "counter_top": 1.0}


@dataclass
class Piece:
    name: str
    label: str  # part label, or "carcass"
    outline: Polygon  # normalised so its bounding box starts at (0, 0)
    holes: List[Polygon] = field(default_factory=list)  # jaali apertures, same frame as outline
    carving: List[Polygon] = field(default_factory=list)  # surface motifs (V-carve), same frame

    @property
    def size(self) -> Tuple[float, float]:
        minx, miny, maxx, maxy = self.outline.bounds
        return maxx - minx, maxy - miny


def _normalise(poly: Polygon, *groups: Sequence[Polygon]) -> Tuple[Polygon, ...]:
    minx, miny, _, _ = poly.bounds
    return (affinity.translate(poly, -minx, -miny), *[[affinity.translate(h, -minx, -miny) for h in g] for g in groups])


def build_cut_pieces(
    front: Dict[str, Part],
    labels: Dict[str, str],
    jaali: Sequence[Polygon],
    structural: Sequence[Part],
    params: MandirParameters,
    carving: Sequence[Polygon] = (),
) -> Tuple[List[Piece], int]:
    """Returns (pieces, orphan_count). Motifs go with the smallest front part containing them."""
    by_area = sorted(front.items(), key=lambda kv: kv[1].outline.area)
    orphans = 0

    def assign(polys: Sequence[Polygon]) -> Dict[str, List[Polygon]]:
        nonlocal orphans
        owners: Dict[str, List[Polygon]] = {pid: [] for pid in front}
        for j in polys:
            owner = next((pid for pid, part in by_area if part.outline.contains(j.centroid)), None)
            # The router must stay on the board: trim motifs that spill over their part's edge.
            clipped = largest_polygon(j.intersection(front[owner].outline)) if owner is not None else None
            if clipped is None:
                orphans += 1
            else:
                owners[owner].append(clipped)
        return owners

    owners, carved = assign(jaali), assign(carving)

    pieces: List[Piece] = []
    for pid, part in front.items():
        label = labels[pid]
        if label in HORIZONTAL_DEPTH_FRACTION:
            minx, _, maxx, _ = part.outline.bounds
            depth = params.depth_mm * HORIZONTAL_DEPTH_FRACTION[label]
            pieces.append(Piece(part.name, label, box(0, 0, maxx - minx, depth)))
        else:
            outline, holes, carve = _normalise(part.outline, owners[pid], carved[pid])
            pieces.append(Piece(part.name, label, outline, holes, carve))
    for part in structural:
        (outline,) = _normalise(part.outline)
        pieces.append(Piece(part.name, "carcass", outline))
    return pieces, orphans


# ---------------------------------------------------------------- nesting (MaxRects, best-short-side-fit)

@dataclass
class Placement:
    piece: Piece
    x: float
    y: float
    rotated: bool

    def placed(self, poly: Polygon) -> Polygon:
        if self.rotated:  # 90° CCW, then shift back into the positive quadrant
            w = self.piece.size[1]
            poly = affinity.translate(affinity.rotate(poly, 90, origin=(0, 0)), w, 0)
        return affinity.translate(poly, self.x, self.y)


@dataclass
class Sheet:
    width: float
    height: float
    free: List[Tuple[float, float, float, float]]  # x, y, w, h
    placements: List[Placement] = field(default_factory=list)
    label: str = ""  # e.g. material name, printed on the nested DXF

    @property
    def used_area(self) -> float:
        return sum(p.piece.outline.area for p in self.placements)

    @property
    def utilisation(self) -> float:
        return self.used_area / (self.width * self.height)


def _split(free: List[Tuple[float, float, float, float]], used: Tuple[float, float, float, float]):
    ux, uy, uw, uh = used
    out = []
    for fx, fy, fw, fh in free:
        if ux >= fx + fw or ux + uw <= fx or uy >= fy + fh or uy + uh <= fy:
            out.append((fx, fy, fw, fh))
            continue
        if ux > fx:
            out.append((fx, fy, ux - fx, fh))
        if ux + uw < fx + fw:
            out.append((ux + uw, fy, fx + fw - ux - uw, fh))
        if uy > fy:
            out.append((fx, fy, fw, uy - fy))
        if uy + uh < fy + fh:
            out.append((fx, uy + uh, fw, fy + fh - uy - uh))
    # Drop rectangles contained in another.
    pruned = []
    for i, a in enumerate(out):
        contained = any(
            j != i and a[0] >= b[0] and a[1] >= b[1] and a[0] + a[2] <= b[0] + b[2] and a[1] + a[3] <= b[1] + b[3]
            and (a != b or j < i)
            for j, b in enumerate(out)
        )
        if not contained:
            pruned.append(a)
    return pruned


def nest(
    pieces: Sequence[Piece], sheet_w: float, sheet_h: float, spacing: float, edge_margin: float, allow_rotation: bool
) -> Tuple[List[Sheet], List[Piece]]:
    """Pack piece bounding boxes (+ spacing for the tool path) onto as few sheets as possible."""
    usable_w, usable_h = sheet_w - 2 * edge_margin, sheet_h - 2 * edge_margin
    sheets: List[Sheet] = []
    oversize: List[Piece] = []

    def new_sheet() -> Sheet:
        return Sheet(sheet_w, sheet_h, free=[(edge_margin, edge_margin, usable_w + spacing, usable_h + spacing)])

    order = sorted(pieces, key=lambda p: (max(p.size), p.size[0] * p.size[1]), reverse=True)
    for piece in order:
        w, h = piece.size
        options = [(w, h, False)] + ([(h, w, True)] if allow_rotation and abs(w - h) > 1e-6 else [])
        if not any(ow <= usable_w + 1e-6 and oh <= usable_h + 1e-6 for ow, oh, _ in options):
            oversize.append(piece)
            continue

        def best_fit(sheet: Sheet) -> Optional[Tuple[float, float, float, bool]]:
            best = None
            for ow, oh, rot in options:
                need_w, need_h = ow + spacing, oh + spacing
                for fx, fy, fw, fh in sheet.free:
                    if need_w <= fw + 1e-6 and need_h <= fh + 1e-6:
                        score = min(fw - need_w, fh - need_h)
                        if best is None or score < best[0]:
                            best = (score, fx, fy, rot)
            return best

        candidates = [(fit, s) for s in sheets if (fit := best_fit(s)) is not None]
        if candidates:
            (_, x, y, rot), sheet = min(candidates, key=lambda c: c[0][0])
        else:
            sheet = new_sheet()
            sheets.append(sheet)
            _, x, y, rot = best_fit(sheet)
        ow, oh = (h, w) if rot else (w, h)
        sheet.placements.append(Placement(piece, x, y, rot))
        sheet.free = _split(sheet.free, (x, y, ow + spacing, oh + spacing))
    return sheets, oversize


# ---------------------------------------------------------------- CNC checks & quote

def too_small_for_tool(hole: Polygon, tool_diameter: float) -> bool:
    """An aperture the end mill cannot enter: shrinking it by the tool radius leaves nothing."""
    return hole.buffer(-tool_diameter / 2).is_empty


def cut_length(pieces: Sequence[Piece]) -> float:
    return sum(p.outline.length + sum(h.length for h in p.holes) for p in pieces)


def passes_for(thickness: float, pass_depth: float) -> int:
    return max(1, math.ceil(thickness / pass_depth))
