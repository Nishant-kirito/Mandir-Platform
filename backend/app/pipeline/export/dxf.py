from pathlib import Path

import ezdxf
from shapely.geometry import Polygon

from ..types import MandirModel

LAYERS = {"CUT_LINES": 1, "JAALI_VECTORS": 5, "CARVING": 6, "ENGRAVING": 3}  # ACI: red, blue, magenta, green
LABEL_HEIGHT_MM = 12.0


def _add_polygon(msp, poly: Polygon, layer: str) -> None:
    msp.add_lwpolyline(list(poly.exterior.coords)[:-1], close=True, dxfattribs={"layer": layer})
    for interior in poly.interiors:
        msp.add_lwpolyline(list(interior.coords)[:-1], close=True, dxfattribs={"layer": layer})


def write_dxf(model: MandirModel, path: Path) -> None:
    doc = ezdxf.new(dxfversion="R2010", setup=True)
    doc.units = ezdxf.units.MM
    doc.header["$MEASUREMENT"] = 1  # metric
    for name, color in LAYERS.items():
        doc.layers.add(name, color=color)

    msp = doc.modelspace()
    for jaali in model.jaali:
        _add_polygon(msp, jaali, "JAALI_VECTORS")
    for carving in model.carving:
        _add_polygon(msp, carving, "CARVING")
    for part in model.all_parts:
        _add_polygon(msp, part.outline, "CUT_LINES")
        minx, _, _, maxy = part.outline.bounds
        msp.add_text(
            part.name, height=LABEL_HEIGHT_MM, dxfattribs={"layer": "ENGRAVING"}
        ).set_placement((minx, maxy + LABEL_HEIGHT_MM * 0.5))

    doc.saveas(path)
