from dataclasses import dataclass, field
from typing import List, Tuple

from shapely.geometry import Polygon

PointPx = Tuple[int, int]
BoxPx = Tuple[int, int, int, int]  # x0, y0, x1, y1 (image coordinates, y down)


@dataclass
class Part:
    name: str
    kind: str  # "front_component" | "structural"
    outline: Polygon  # millimetres, CAD coordinates (y up)


@dataclass
class MandirModel:
    front_parts: List[Part]
    structural_parts: List[Part]
    jaali: List[Polygon] = field(default_factory=list)  # cut through
    carving: List[Polygon] = field(default_factory=list)  # V-carve / engrave on the surface

    @property
    def all_parts(self) -> List[Part]:
        return self.front_parts + self.structural_parts
