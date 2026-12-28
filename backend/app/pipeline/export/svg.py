from pathlib import Path
from xml.sax.saxutils import escape

from shapely.geometry import Polygon

from ..types import MandirModel

STYLE = {
    "CUT_LINES": 'fill="none" stroke="#f59e0b" stroke-width="{w}"',
    "JAALI_VECTORS": 'fill="none" stroke="#38bdf8" stroke-width="{w}"',
    "CARVING": 'fill="none" stroke="#c026d3" stroke-width="{w}"',
}
MARGIN_MM = 60.0


def _path_d(poly: Polygon, max_y: float) -> str:
    def ring(coords):
        pts = [f"{x:.2f},{max_y - y:.2f}" for x, y in list(coords)[:-1]]
        return "M" + " L".join(pts) + " Z"

    return " ".join([ring(poly.exterior.coords)] + [ring(i.coords) for i in poly.interiors])


def write_svg(model: MandirModel, path: Path) -> None:
    """Preview of the DXF content (mm units, y flipped for screen coordinates)."""
    parts = model.all_parts
    minx = min(p.outline.bounds[0] for p in parts) - MARGIN_MM
    miny = min(p.outline.bounds[1] for p in parts) - MARGIN_MM
    maxx = max(p.outline.bounds[2] for p in parts) + MARGIN_MM
    maxy = max(p.outline.bounds[3] for p in parts) + MARGIN_MM
    stroke = max((maxx - minx) / 800, 1.0)

    body = [
        f'<path d="{_path_d(j, maxy)}" {STYLE["JAALI_VECTORS"].format(w=stroke * 0.6)}/>' for j in model.jaali
    ] + [f'<path d="{_path_d(c, maxy)}" {STYLE["CARVING"].format(w=stroke * 0.4)}/>' for c in model.carving]
    for part in parts:
        body.append(f'<path d="{_path_d(part.outline, maxy)}" {STYLE["CUT_LINES"].format(w=stroke)}/>')
        if part.kind != "structural":
            continue
        bx, _, _, by = part.outline.bounds
        body.append(
            f'<text x="{bx:.1f}" y="{maxy - by - 10:.1f}" fill="#94a3b8" font-size="{stroke * 8:.1f}" '
            f'font-family="sans-serif">{escape(part.name)}</text>'
        )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{minx:.1f} 0 '
        f'{maxx - minx:.1f} {maxy - miny:.1f}">' + "".join(body) + "</svg>"
    )
    path.write_text(svg, encoding="utf-8")
