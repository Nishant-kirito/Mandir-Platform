"""Design sheet: front elevation with the side panels / doors drawn flat beside it, dimensioned in inches or mm."""
from pathlib import Path
from typing import List
from xml.sax.saxutils import escape

import ezdxf
from shapely.geometry import Polygon

from .template import Component, Design, Dimension

FILL = {
    "back": "#f4ead8", "bay": "#efe3cc", "shelf": "#c99a62", "pillar": "#d4a46a", "valance": "#e0a458",
    "counter": "#ead9b8", "drawer": "#d9b07a", "plinth": "#b98a55", "canopy": "#c6965c", "tier": "#ddb27a",
    "finial": "#c48f4f", "shikhar": "#d6a568", "kalash": "#e3b04b", "door": "#ecd3a8", "side": "#ecd3a8", "side_seen": "#e6d6b8",
    "mullion": "#d4a46a", "addon": "#e4e4e4", "crown_traced": "#ddb27a",
}
HOLE_FILL = "#fffaf0"
CARVE_FILL = "#7a4a1f"


def fmt_length(mm: float, units: str) -> str:
    if units == "mm":
        return f"{mm:.0f} mm"
    quarters = round(mm / 25.4 * 4)
    whole, frac = divmod(quarters, 4)
    return f"{whole}{['', ' ¼', ' ½', ' ¾'][frac]}\u2033"


def _path(poly: Polygon, flip) -> str:
    def ring(coords) -> str:
        pts = [flip(x, y) for x, y in list(coords)[:-1]]
        return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + " Z"

    return " ".join([ring(poly.exterior.coords), *[ring(i.coords) for i in poly.interiors]])


def render_svg(design: Design, units: str = "in") -> str:
    comps = sorted(design.components, key=lambda c: c.z_mm)
    xs = [v for c in comps for v in (c.outline.bounds[0], c.outline.bounds[2])]
    ys = [v for c in comps for v in (c.outline.bounds[1], c.outline.bounds[3])]
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    span = max(maxx - minx, maxy - miny)
    pad = 0.09 * span
    fs = span * 0.016
    title_h = fs * 5
    vx0, vy0 = minx - pad, -(maxy + pad)
    vw, vh = (maxx - minx) + 2 * pad, (maxy - miny) + 2 * pad + title_h
    flip = lambda x, y: (x, -y)  # noqa: E731

    out: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vx0:.1f} {vy0:.1f} {vw:.1f} {vh:.1f}" '
        f'font-family="Helvetica, Arial, sans-serif">',
        "<defs><marker id='arr' viewBox='0 0 10 10' refX='10' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'>"
        "<path d='M0,0 L10,5 L0,10 z' fill='#334155'/></marker></defs>",
        f'<rect x="{vx0:.1f}" y="{vy0:.1f}" width="{vw:.1f}" height="{vh:.1f}" fill="#ffffff"/>',
    ]
    stroke = 'stroke="#3b2a1a" stroke-width="1" vector-effect="non-scaling-stroke"'
    comps = [c for c in comps if c.cut] + [c for c in comps if not c.cut]   # reference outlines go on top of the boards
    ref_stroke = 'stroke="#64748b" stroke-width="1" stroke-dasharray="6 4" vector-effect="non-scaling-stroke"'
    for c in comps:
        if not c.cut:   # reference only: dashed, pale, never to be cut
            bx0, by0, bx1, by1 = c.outline.bounds
            out.append(f'<g data-key="{c.key}" data-reference="true"><title>{escape(c.name)} (reference, not cut)</title>')
            out.append(f'<path d="{_path(c.outline, flip)}" fill="#e2e8f0" fill-opacity="0.55" fill-rule="evenodd" {ref_stroke}/></g>')
            if min(bx1 - bx0, by1 - by0) > fs * 2:
                out.append(f'<text x="{(bx0 + bx1) / 2:.1f}" y="{-(by0 + by1) / 2:.1f}" font-size="{fs * 0.8:.1f}" text-anchor="middle" '
                           f'fill="#475569" font-style="italic">ref</text>')
            continue
        out.append(f'<g data-key="{c.key}"><title>{escape(c.name)}</title>')
        out.append(f'<path d="{_path(c.outline, flip)}" fill="{FILL.get(c.role, "#e5c9a0")}" fill-rule="evenodd" {stroke}/>')
        for h in c.holes:
            out.append(f'<path d="{_path(h, flip)}" fill="{HOLE_FILL}" fill-rule="evenodd" {stroke}/>')
        for k in c.carving:
            out.append(f'<path d="{_path(k, flip)}" fill="{CARVE_FILL}" fill-opacity="0.55" fill-rule="evenodd" stroke="none"/>')
        out.append("</g>")
        if c.view == "flat":
            bx0, by0, bx1, _ = c.outline.bounds
            out.append(
                f'<text x="{(bx0 + bx1) / 2:.1f}" y="{-by0 + fs * 1.8:.1f}" font-size="{fs:.1f}" text-anchor="middle" '
                f'fill="#334155" font-weight="600">{escape(c.name.upper())} (FLAT)</text>'
            )

    for d in design.dims:
        out.extend(_svg_dim(d, units, fs))

    p = design.params
    if any(not c.cut for c in comps):
        out.append(f'<text x="{minx:.1f}" y="{-miny + pad * 0.6 + title_h * 0.5 + fs * 1.6:.1f}" font-size="{fs * 0.9:.1f}" fill="#475569">'
                   f'Dashed grey = reference only (skipped pillars, deity niches, cast add-ons): not cut</text>')
    title = (f"Front elevation · side panels drawn flat · {fmt_length(p.width_mm, units)} W × "
             f"{fmt_length(p.height_mm, units)} H × {fmt_length(p.depth_mm, units)} D · board {fmt_length(p.thickness_mm, 'mm')}")
    ty = -miny + pad * 0.6 + title_h * 0.5
    out.append(f'<text x="{(minx + maxx) / 2:.1f}" y="{ty:.1f}" font-size="{fs * 1.2:.1f}" text-anchor="middle" fill="#0f172a" font-weight="700">'
               f'{escape(title)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def _svg_dim(d: Dimension, units: str, fs: float) -> List[str]:
    (ax, ay), (bx, by) = d.a, d.b
    length = abs(by - ay) if d.vertical else abs(bx - ax)
    if length < 1:
        return []
    line = 'stroke="#334155" stroke-width="0.8" vector-effect="non-scaling-stroke"'
    text = escape(fmt_length(length, units))
    if d.vertical:
        x = ax + d.offset
        y0, y1 = -ay, -by
        return [
            f'<line x1="{ax:.1f}" y1="{y0:.1f}" x2="{x:.1f}" y2="{y0:.1f}" {line} stroke-dasharray="4 3"/>',
            f'<line x1="{bx:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y1:.1f}" {line} stroke-dasharray="4 3"/>',
            f'<line x1="{x:.1f}" y1="{y0:.1f}" x2="{x:.1f}" y2="{y1:.1f}" {line} marker-start="url(#arr)" marker-end="url(#arr)"/>',
            f'<text x="{x - fs * 0.4:.1f}" y="{(y0 + y1) / 2:.1f}" font-size="{fs:.1f}" text-anchor="middle" fill="#0f172a" '
            f'transform="rotate(-90 {x - fs * 0.4:.1f} {(y0 + y1) / 2:.1f})">{text}</text>',
        ]
    y = -(ay + d.offset)
    return [
        f'<line x1="{ax:.1f}" y1="{-ay:.1f}" x2="{ax:.1f}" y2="{y:.1f}" {line} stroke-dasharray="4 3"/>',
        f'<line x1="{bx:.1f}" y1="{-by:.1f}" x2="{bx:.1f}" y2="{y:.1f}" {line} stroke-dasharray="4 3"/>',
        f'<line x1="{ax:.1f}" y1="{y:.1f}" x2="{bx:.1f}" y2="{y:.1f}" {line} marker-start="url(#arr)" marker-end="url(#arr)"/>',
        f'<text x="{(ax + bx) / 2:.1f}" y="{y - fs * 0.4:.1f}" font-size="{fs:.1f}" text-anchor="middle" fill="#0f172a">{text}</text>',
    ]


def write_sheet_dxf(design: Design, path: Path, units: str = "in") -> None:
    """The same sheet for CorelDRAW / AutoCAD: cut lines, jaali, carving, dimensions and labels on separate layers."""
    doc = ezdxf.new(dxfversion="R2010", setup=True)
    doc.units = ezdxf.units.MM
    for name, color in {"CUT_LINES": 1, "JAALI_VECTORS": 5, "CARVING": 6, "DIMENSIONS": 8, "LABELS": 3, "REFERENCE_NOT_CUT": 9}.items():
        doc.layers.add(name, color=color)
    msp = doc.modelspace()

    def poly(p: Polygon, layer: str) -> None:
        msp.add_lwpolyline(list(p.exterior.coords)[:-1], close=True, dxfattribs={"layer": layer})
        for i in p.interiors:
            msp.add_lwpolyline(list(i.coords)[:-1], close=True, dxfattribs={"layer": layer})

    span = max(design.params.width_mm, design.params.height_mm)
    for c in design.components:
        if not c.cut:   # pillars, deity niches, cast figures: shown for reference, never on a cutting layer
            poly(c.outline, "REFERENCE_NOT_CUT")
            continue
        poly(c.outline, "CUT_LINES")
        for h in c.holes:
            poly(h, "JAALI_VECTORS")
        for k in c.carving:
            poly(k, "CARVING")
        if c.view == "flat":
            bx0, by0, bx1, _ = c.outline.bounds
            msp.add_text(f"{c.name} (flat)", height=span * 0.012, dxfattribs={"layer": "LABELS"}).set_placement(
                ((bx0 + bx1) / 2, by0 - span * 0.03), align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)
    for d in design.dims:
        (ax, ay), (bx, by) = d.a, d.b
        length = abs(by - ay) if d.vertical else abs(bx - ax)
        if length < 1:
            continue
        base = (ax + d.offset, ay) if d.vertical else (ax, ay + d.offset)
        dim = msp.add_linear_dim(
            base=base, p1=d.a, p2=d.b, angle=90 if d.vertical else 0, text=fmt_length(length, units),
            override={"dimtxt": span * 0.012, "dimasz": span * 0.008}, dxfattribs={"layer": "DIMENSIONS"},
        )
        dim.render()
    doc.saveas(path)
