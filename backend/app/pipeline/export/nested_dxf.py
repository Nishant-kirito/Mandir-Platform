from pathlib import Path
from typing import Sequence

import ezdxf
from shapely import affinity
from shapely.geometry import Polygon

from ..nesting import Sheet

SHEET_GAP_MM = 300.0
LAYERS = {"SHEET": 8, "CUT_LINES": 1, "JAALI_VECTORS": 5, "CARVING": 6, "ENGRAVING": 3}


def _poly(msp, poly: Polygon, layer: str) -> None:
    msp.add_lwpolyline(list(poly.exterior.coords)[:-1], close=True, dxfattribs={"layer": layer})


def write_nested_dxf(sheets: Sequence[Sheet], path: Path) -> None:
    """Sheets side by side (mm). CUT_LINES = outside profile, JAALI_VECTORS = inside profile, CARVING = V-carve."""
    doc = ezdxf.new(dxfversion="R2010", setup=True)
    doc.units = ezdxf.units.MM
    doc.header["$MEASUREMENT"] = 1
    for name, color in LAYERS.items():
        doc.layers.add(name, color=color)
    msp = doc.modelspace()

    offset = 0.0
    for i, sheet in enumerate(sheets):
        msp.add_lwpolyline(
            [(offset, 0), (offset + sheet.width, 0), (offset + sheet.width, sheet.height), (offset, sheet.height)],
            close=True, dxfattribs={"layer": "SHEET"},
        )
        msp.add_text(f"SHEET {i + 1}" + (f" - {sheet.label}" if sheet.label else ""), height=40, dxfattribs={"layer": "SHEET"}).set_placement((offset, sheet.height + 20))
        for pl in sheet.placements:
            outline = pl.placed(pl.piece.outline)
            outline = affinity.translate(outline, offset, 0)
            _poly(msp, outline, "CUT_LINES")
            for hole in pl.piece.holes:
                _poly(msp, affinity.translate(pl.placed(hole), offset, 0), "JAALI_VECTORS")
            for carving in pl.piece.carving:
                _poly(msp, affinity.translate(pl.placed(carving), offset, 0), "CARVING")
            minx, miny, maxx, maxy = outline.bounds
            label_h = max(6.0, min(18.0, (maxy - miny) / 4))
            msp.add_text(pl.piece.name, height=label_h, dxfattribs={"layer": "ENGRAVING"}).set_placement(
                (minx + 4, miny + 4)
            )
        offset += sheet.width + SHEET_GAP_MM
    doc.saveas(path)
