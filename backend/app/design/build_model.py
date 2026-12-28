"""Design -> everything downstream: 3D model geometry, flat cut pieces, production DXF/SVG layout."""
from typing import List, Tuple

from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from ..pipeline.nesting import Piece, _normalise
from ..pipeline.types import MandirModel, Part
from ..schemas import AddOn, CutPiece, DesignComponent, InlayGroup, ModelGeometry, ModelPart, MandirParameters, PartLabel, ReferencePart
from .template import SHELF_DEPTH_FRACTION, Component, Design

LAYOUT_GAP_MM = 50.0


def _ring(poly: Polygon) -> List[Tuple[float, float]]:
    return [(round(x, 2), round(y, 2)) for x, y in list(poly.exterior.coords)[:-1]]


def carcass_pieces(design: Design) -> List[Tuple[str, float, float]]:
    """Boards the elevation does not show: sides, top, bottom and the plain board behind a backlit jaali."""
    p = design.params
    e, T, D = p.edge_mm, p.thickness_mm, p.depth_mm
    carcass_w = p.width_mm - 2 * e
    side_h = p.base_mm + p.counter_mm + p.body_height_mm
    pieces = [
        ("Left side", D, side_h),
        ("Right side", D, side_h),
        ("Top", carcass_w - 2 * T, D),
        ("Bottom", carcass_w - 2 * T, D),
    ]
    back = next((c for c in design.components if c.key == "back"), None)
    if back is not None and back.label == PartLabel.jaali_insert:
        minx, miny, maxx, maxy = back.outline.bounds
        pieces.append(("Backlight board", maxx - minx, maxy - miny))
    return pieces


def _horizontal_depth(c: Component, depth: float) -> float:
    if c.role == "shelf":
        return depth * SHELF_DEPTH_FRACTION
    return depth + max(0.0, c.z_mm)


GROUP_NAMES = {"front_frame": "Front frame (pillars + arch, one piece)"}


def grouped(design: Design) -> Tuple[List[Component], List[str]]:
    """Components as they are cut: boards sharing a group (e.g. pillars and the arch between them) become one piece
    cut from a single sheet, never cut separately and joined. Returns (components, notes)."""
    out, notes, groups = [], [], {}
    for c in design.components:
        if c.cut and c.group:
            groups.setdefault(c.group, []).append(c)
        elif c.cut:
            out.append(c)
    for key, members in groups.items():
        merged = unary_union([m.outline for m in members])
        if len(members) < 2 or not isinstance(merged, Polygon):  # not touching (e.g. pillars without an arch)
            out += members
            continue
        first = members[0]
        out.append(Component(
            key, GROUP_NAMES.get(key, key.replace("_", " ").title()), first.role, first.label, first.view, merged,
            [h for m in members for h in m.holes], [k for m in members for k in m.carving], first.z_mm, first.depth_mm,
        ))
        notes.append(f"{GROUP_NAMES.get(key, key)}: {', '.join(m.name for m in members)} are cut as one piece.")
    return out, notes


def cut_pieces(design: Design) -> List[Piece]:
    out: List[Piece] = []
    for c in grouped(design)[0]:
        label = c.label.value
        if c.role in ("counter", "canopy", "shelf"):
            minx, _, maxx, _ = c.outline.bounds
            out.append(Piece(c.name, label, box(0, 0, maxx - minx, _horizontal_depth(c, design.params.depth_mm))))
        else:
            outline, holes, carving = _normalise(c.outline, c.holes, c.carving)
            out.append(Piece(c.name, label, outline, holes, carving))
    for name, w, h in carcass_pieces(design):
        out.append(Piece(name, "carcass", box(0, 0, w, h)))
    return out


def model_geometry(design: Design, revision: int) -> ModelGeometry:
    p = design.params
    parts = []
    for c in design.components:
        if not c.cut:
            continue
        outline, holes, carving = c.translated(c.closed_dx) if c.view == "flat" else (c.outline, c.holes, c.carving)
        parts.append(ModelPart(
            id=c.key, name=c.name, label=c.label, outline_mm=_ring(outline),
            holes_mm=[_ring(h) for h in holes], carving_mm=[_ring(k) for k in carving],
            z_mm=round(c.z_mm, 2), depth_mm=round(c.depth_mm, 2) if c.depth_mm else None,
            hinge_x_mm=c.hinge_x, open_deg=c.open_deg,
        ))
    front = [c for c in design.front if c.cut]
    return ModelGeometry(
        revision=revision,
        parameters=MandirParameters(
            width_mm=p.width_mm, height_mm=p.height_mm, depth_mm=p.depth_mm, material_thickness=p.thickness_mm
        ),
        front_parts=parts,
        structural_parts=[{"name": n, "width_mm": round(w, 1), "height_mm": round(h, 1)} for n, w, h in carcass_pieces(design)],
        jaali_mm=[_ring(h) for c in front for h in c.holes],
        carving_mm=[_ring(k) for c in front for k in c.carving],
        cut_pieces=[
            CutPiece(
                name=pc.name, label=pc.label, width_mm=round(pc.size[0], 1), height_mm=round(pc.size[1], 1),
                outline_mm=_ring(pc.outline), holes_mm=[_ring(h) for h in pc.holes], carving_mm=[_ring(k) for k in pc.carving],
            )
            for pc in cut_pieces(design)
        ],
        source="design",
        addons=[AddOn(name=n, type=addon_type(n), width_mm=w, height_mm=h) for n, _, w, h in design.addons],
        inlay=[InlayGroup(name=g.name, rgb=g.rgb, patches=g.pockets, area_mm2=g.area_mm2, resin=g.resin) for g in design.inlay],
        carcass_mm=(round(p.edge_mm, 1), round(p.plinth_mm, 1), round(p.width_mm - p.edge_mm, 1),
                    round(p.plinth_mm + p.base_mm + p.counter_mm + p.body_height_mm, 1)),
        finish=p.finish,
    )


def addon_type(name: str) -> str:
    n = name.lower()
    if n.startswith("elephant"):
        return "elephant"
    if n.startswith("peacock"):
        return "peacock"
    if "capital" in n or "column" in n:
        return "pillar_capital"
    return "figure"


def production_model(design: Design) -> MandirModel:
    """Every board at its sheet position (elevation + flat panels), carcass boards laid out to the right."""
    cut = grouped(design)[0]
    front = [Part(c.name, "front_component", c.outline) for c in cut]
    right = max(c.outline.bounds[2] for c in design.components) + 2 * LAYOUT_GAP_MM
    structural, x = [], right
    for name, w, h in carcass_pieces(design):
        structural.append(Part(name, "structural", box(x, 0, x + w, h)))
        x += w + LAYOUT_GAP_MM
    return MandirModel(
        front_parts=front,
        structural_parts=structural,
        jaali=[h for c in cut for h in c.holes],
        carving=[k for c in cut for k in c.carving],
    )


def component_summaries(design: Design) -> List[DesignComponent]:
    out = []
    for c in design.components:
        if not c.cut:
            continue
        minx, miny, maxx, maxy = c.outline.bounds
        out.append(DesignComponent(
            key=c.key, name=c.name, role=c.role, label=c.label, view=c.view,
            width_mm=round(maxx - minx, 1), height_mm=round(maxy - miny, 1), holes=len(c.holes), carving=len(c.carving),
        ))
    return out



REFERENCE_NOTES = {
    "pillar": "Skipped: pillars are not cut. Cast capitals and a built-up column, priced as an add-on.",
    "add_on": "Cast resin / 3D-printed module: not cut from sheet, priced at its catalogue cost.",
    "opening": "Not modelled: a deity niche or lit recess, drawn only so the layout can be checked.",
}


def reference_parts(design: Design) -> List[ReferencePart]:
    """Everything the photo shows that is deliberately not cut, so it can be checked against the photo."""
    out = []
    for c in design.components:
        if c.cut or c.view != "front":
            continue
        kind = "pillar" if c.role in ("pillar", "mullion") else "add_on" if c.role == "addon" else "opening"
        minx, miny, maxx, maxy = c.outline.bounds
        out.append(ReferencePart(name=c.name, kind=kind, width_mm=round(maxx - minx, 1), height_mm=round(maxy - miny, 1),
                                 note=REFERENCE_NOTES[kind]))
    return out
