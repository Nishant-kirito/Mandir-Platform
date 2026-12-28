from typing import Dict, List, Sequence, Tuple

from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box
from shapely.validation import make_valid

from ..schemas import DetectedPart, MandirParameters
from .calibration import PixelToMM
from .parts import NON_CUT_LABELS
from .regularize import smooth_jaali
from .types import MandirModel, Part

LAYOUT_GAP_MM = 100.0


def largest_polygon(geom) -> Polygon | None:
    geom = make_valid(geom)
    polys = [g for g in _polygons(geom) if not g.is_empty and g.area > 0]
    return max(polys, key=lambda p: p.area) if polys else None


def _polygons(geom) -> List[Polygon]:
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        return [p for g in geom.geoms for p in _polygons(g)]
    return []


def outline_mm(outline_px: Polygon, cal: PixelToMM, frame: Polygon) -> Polygon | None:
    poly = largest_polygon(Polygon(cal.points(list(outline_px.exterior.coords)[:-1])))
    return largest_polygon(poly.intersection(frame)) if poly is not None else None


def build_front_parts(
    parts: Sequence[DetectedPart], fitted: Dict[str, Tuple[Polygon, str]], cal: PixelToMM, params: MandirParameters
) -> Dict[str, Part]:
    """Front-elevation cut parts (from regularized pixel outlines) keyed by part id, clipped to the overall frame."""
    frame = box(0, 0, params.width_mm, params.height_mm)
    out: Dict[str, Part] = {}
    for p in parts:
        if p.label.value in NON_CUT_LABELS or p.id not in fitted:
            continue
        outline = outline_mm(fitted[p.id][0], cal, frame)
        if outline is not None:
            out[p.id] = Part(name=f"{p.label.value}_{p.id}", kind="front_component", outline=outline)
    return out


def build_jaali(
    jaali_px: Sequence[Sequence[Tuple[float, float]]], cal: PixelToMM, params: MandirParameters,
    min_area_mm2: float, max_paths: int,
) -> Tuple[List[Polygon], int]:
    """All lattice contours in mm (largest first, capped). Returns (exported, detected_count)."""
    frame = box(0, 0, params.width_mm, params.height_mm)
    polys = []
    for path in jaali_px:
        if len(path) < 3:
            continue
        poly = largest_polygon(Polygon(cal.points(smooth_jaali(path))))
        poly = largest_polygon(poly.intersection(frame)) if poly is not None else None
        if poly is not None and poly.area >= min_area_mm2:
            polys.append(poly)
    polys.sort(key=lambda p: p.area, reverse=True)
    return polys[:max_paths], len(polys)


def count_jaali_per_part(front: Dict[str, Part], jaali: Sequence[Polygon]) -> Dict[str, int]:
    """Each jaali contour is attributed to the smallest front part containing its centroid."""
    counts = {pid: 0 for pid in front}
    by_area = sorted(front.items(), key=lambda kv: kv[1].outline.area)
    for poly in jaali:
        c = poly.centroid
        for pid, part in by_area:
            if part.outline.contains(c):
                counts[pid] += 1
                break
    return counts


def build_structural_parts(params: MandirParameters, origin_x: float) -> List[Part]:
    """Flat carcass parts implied by the dimensions (the photo shows only the front), laid out right of the elevation."""
    w, h, d, t = params.width_mm, params.height_mm, params.depth_mm, params.material_thickness
    inner_h = h - 2 * t
    specs = [
        ("base_plate", w, d),
        ("top_plate", w, d),
        ("left_side_panel", d, inner_h),
        ("right_side_panel", d, inner_h),
        ("back_panel_carcass", w - 2 * t, inner_h),
    ]
    parts, x = [], origin_x
    for name, pw, ph in specs:
        parts.append(Part(name=name, kind="structural", outline=box(x, 0, x + pw, ph)))
        x += pw + LAYOUT_GAP_MM
    return parts


def part_size(part: Part) -> Tuple[float, float]:
    minx, miny, maxx, maxy = part.outline.bounds
    return maxx - minx, maxy - miny
