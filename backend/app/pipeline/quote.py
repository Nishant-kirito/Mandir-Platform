"""Nesting per material + CNC readiness + quote for the latest saved revision."""
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List

from shapely.geometry import Polygon

from ..schemas import (
    AddonLine, Artifact, CncCheck, InlayLine, Material, MaterialLine, ModelGeometry, NestedSheet, NestingRequest, NestingResult, PlacedPiece,
    Quote,
)
from .export.nested_dxf import write_nested_dxf
from .nesting import Piece, Sheet, nest, passes_for, too_small_for_tool

DEFAULT_MATERIAL_ID = "default"


def _human(name: str) -> str:
    return name.replace("_", " ")


def _ring(poly: Polygon) -> list:
    return [(round(x, 1), round(y, 1)) for x, y in list(poly.exterior.coords)[:-1]]


def _library(model: ModelGeometry, req: NestingRequest) -> List[Material]:
    if req.materials:
        return req.materials
    return [
        Material(
            id=DEFAULT_MATERIAL_ID, name=f"{model.parameters.material_thickness:g} mm board",
            thickness_mm=model.parameters.material_thickness, sheet_width_mm=req.sheet_width_mm,
            sheet_height_mm=req.sheet_height_mm, sheet_price=req.sheet_price,
        )
    ]


def plan_production(
    model: ModelGeometry, req: NestingRequest, out_dir: Path, dxf_name: str, artifact_url: Callable[[str], str]
) -> NestingResult:
    pieces = [
        Piece(
            p.name, p.label, Polygon(p.outline_mm),
            [Polygon(h) for h in p.holes_mm if len(h) >= 3], [Polygon(c) for c in p.carving_mm if len(c) >= 3],
        )
        for p in model.cut_pieces
    ]
    library = _library(model, req)
    by_id = {m.id: m for m in library}
    fallback = library[0]

    def material_for(piece: Piece) -> Material:
        mid = req.overrides.get(piece.name) or req.assignments.get(piece.label)
        return by_id.get(mid, fallback) if mid else fallback

    groups: Dict[str, List[Piece]] = defaultdict(list)
    for piece in pieces:
        groups[material_for(piece).id].append(piece)

    sheets: List[Sheet] = []
    sheet_material: List[Material] = []
    oversize: List[Piece] = []
    lines: List[MaterialLine] = []
    minutes = 0.0
    cut_len_total = 0.0
    for material in library:  # library order keeps the output stable
        group = groups.get(material.id)
        if not group:
            continue
        mat_sheets, mat_over = nest(
            group, material.sheet_width_mm, material.sheet_height_mm, req.spacing_mm, req.edge_margin_mm,
            req.allow_rotation,
        )
        for s in mat_sheets:
            s.label = f"{material.name} ({material.thickness_mm:g} mm)"
        sheets += mat_sheets
        sheet_material += [material] * len(mat_sheets)
        oversize += mat_over

        nested = [p.piece for s in mat_sheets for p in s.placements]
        passes = passes_for(material.thickness_mm, req.pass_depth_mm)
        profile = sum(p.outline.length + sum(h.length for h in p.holes) for p in nested)
        carve = sum(c.length for p in nested for c in p.carving)
        cut_len_total += profile + carve
        minutes += profile * passes / req.feed_rate_mm_per_min + carve / req.carve_feed_mm_per_min
        minutes += req.setup_minutes_per_sheet * len(mat_sheets)
        lines.append(MaterialLine(
            material_id=material.id, name=material.name, thickness_mm=material.thickness_mm, pieces=len(nested),
            sheets=len(mat_sheets), sheet_price=material.sheet_price,
            cost=round(len(mat_sheets) * material.sheet_price, 2), passes=passes,
        ))

    write_nested_dxf(sheets, out_dir / dxf_name)
    nested_all = [p.piece for s in sheets for p in s.placements]

    # --- CNC readiness
    checks: List[CncCheck] = []
    invalid = [p.name for p in pieces if not p.outline.is_valid or any(not h.is_valid for h in p.holes)]
    loops = sum(1 + len(p.holes) + len(p.carving) for p in pieces)
    checks.append(
        CncCheck(level="error", title=f"{len(invalid)} parts have self-intersecting outlines", detail=", ".join(map(_human, invalid)))
        if invalid
        else CncCheck(level="ok", title=f"All {loops} contours are closed polylines", detail="Exported as closed LWPOLYLINE in millimetres.")
    )
    small = [(p.name, sum(too_small_for_tool(h, req.tool_diameter_mm) for h in p.holes)) for p in pieces]
    small = [(n, c) for n, c in small if c]
    if small:
        checks.append(CncCheck(
            level="warning",
            title=f"{sum(c for _, c in small)} jaali apertures are narrower than the {req.tool_diameter_mm:g} mm cutter",
            detail="Use a smaller bit or V-carve for: " + ", ".join(f"{_human(n)} ({c})" for n, c in small),
        ))
    elif any(p.holes for p in pieces):
        checks.append(CncCheck(level="ok", title=f"Every jaali aperture fits a {req.tool_diameter_mm:g} mm cutter"))
    if any(p.holes for p in pieces):
        checks.append(CncCheck(
            level="ok",
            title=f"Inside corners will be rounded to R{req.tool_diameter_mm / 2:g} mm",
            detail="Normal for routed jaali; use a laser if sharp corners are required.",
        ))
    carvings = sum(len(p.carving) for p in pieces)
    if carvings:
        checks.append(CncCheck(
            level="ok", title=f"{carvings} carving paths on the CARVING layer",
            detail="Surface decoration: assign a V-carve or engraving toolpath (not cut through).",
        ))
    if oversize:
        checks.append(CncCheck(
            level="error",
            title=f"{len(oversize)} parts are larger than their sheet",
            detail="Split, join or choose a bigger sheet for: " + ", ".join(_human(p.name) for p in oversize),
        ))
    if model.orphan_jaali:
        checks.append(CncCheck(
            level="warning",
            title=f"{model.orphan_jaali} motif contours are not inside any part",
            detail="Add or resize the part they belong to in Review parts so they are machined.",
        ))

    # --- Quote
    sheet_cost = sum(line.cost for line in lines)
    machine_cost = minutes / 60 * req.cnc_rate_per_hour
    finish_area = sum(p.outline.area - sum(h.area for h in p.holes) for p in nested_all) / 1e6
    finish_cost = finish_area * req.finish_cost_per_m2

    # Coloured inlay: pockets the CNC cuts, filled with pigmented resin and sanded flush (resin + labour per colour).
    inlay_lines: List[InlayLine] = []
    for g in model.inlay:
        if not g.resin:
            continue
        area_cm2 = g.area_mm2 / 100
        resin_ml = g.area_mm2 * req.inlay_depth_mm / 1000 * req.resin_waste
        cost = resin_ml * req.resin_cost_per_ml + area_cm2 / 100 * req.inlay_labour_per_100cm2 + req.inlay_colour_setup
        inlay_lines.append(InlayLine(name=g.name, rgb=g.rgb, area_cm2=round(area_cm2, 1), resin_ml=round(resin_ml, 1), cost=round(cost, 2)))
    inlay_cost = sum(line.cost for line in inlay_lines)

    # Cast resin / 3D-printed add-ons are bought in at a fixed catalogue price: no sheet, no CNC time.
    addon_lines = [
        AddonLine(name=a.name, type=a.type, price=req.addon_prices.get(a.type, req.addon_prices.get("figure", 0.0)))
        for a in model.addons
    ]
    addon_cost = sum(a.price for a in addon_lines)
    subtotal = sheet_cost + machine_cost + finish_cost + inlay_cost + addon_cost
    margin = subtotal * req.margin_pct / 100

    def r(v: float) -> float:
        return round(v, 2)

    quote = Quote(
        currency=req.currency, materials=lines, sheets=len(sheets), sheet_cost=r(sheet_cost),
        cut_length_m=r(cut_len_total / 1000), passes=max((line.passes for line in lines), default=1),
        machine_minutes=round(minutes, 1), machine_cost=r(machine_cost), finish_area_m2=r(finish_area),
        finish_cost=r(finish_cost), inlay=inlay_lines, inlay_resin_ml=round(sum(l.resin_ml for l in inlay_lines), 1),
        inlay_cost=r(inlay_cost), addons=addon_lines, addon_cost=r(addon_cost), subtotal=r(subtotal), margin=r(margin), total=r(subtotal + margin),
    )

    return NestingResult(
        revision=model.revision,
        request=req,
        sheets=[
            NestedSheet(
                index=i + 1, material_id=m.id, material_name=m.name, thickness_mm=m.thickness_mm,
                width_mm=s.width, height_mm=s.height, utilisation=round(s.utilisation, 4),
                pieces=[
                    PlacedPiece(
                        name=p.piece.name, label=p.piece.label, x_mm=round(p.x, 1), y_mm=round(p.y, 1), rotated=p.rotated,
                        outline_mm=_ring(p.placed(p.piece.outline)), holes_mm=[_ring(p.placed(h)) for h in p.piece.holes],
                        carving_mm=[_ring(p.placed(c)) for c in p.piece.carving],
                    )
                    for p in s.placements
                ],
            )
            for i, (s, m) in enumerate(zip(sheets, sheet_material))
        ],
        oversize=[p.name for p in oversize],
        checks=checks,
        quote=quote,
        artifact=Artifact(
            name=dxf_name, media_type="image/vnd.dxf", url=f"{artifact_url(dxf_name)}?v={int(time.time() * 1000)}"
        ),
    )
