"""Coloured inlay: pockets the CNC cuts into the white board that are then filled with pigmented resin.

Pietra-dura style floral vines on a Corian or marble mandir are not cut through. The router pockets them 2-3 mm deep, a
technician pours each colour of epoxy / acrylic resin into its pockets, and the sheet is sanded flush. That needs three
things the cut list alone does not give: which pockets are *coloured* (resin) as opposed to plain engraving, how many
colours there are (each is a separate mix and pour), and how much resin that is. This module reads the colour of every
carving pocket from the photo and groups the pockets by colour.

It reads colours only from the front elevation, where the photo and the design coincide."""
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
from shapely.geometry import Polygon

from ..pipeline.calibration import PixelToMM

MIN_CHROMA = 14.0           # Lab distance from the board's own tint below which a pocket is plain engraving, not a coloured pour
# hue angle (degrees, in Lab a*/b* relative to the board's tint) -> pigment name. Red wraps round zero.
HUES = [(0, 20, "red"), (20, 55, "orange"), (55, 105, "gold"), (105, 190, "green"), (190, 270, "blue"), (270, 310, "purple"), (310, 345, "pink"), (345, 361, "red")]
PLAIN = "engraved only"


@dataclass
class InlayGroup:
    name: str            # pigment colour, or "engraved only"
    rgb: Tuple[int, int, int]
    pockets: int
    area_mm2: float
    resin: bool          # True: filled with pigmented resin; False: plain engraving, left unfilled


def _name_of_angle(deg: np.ndarray) -> np.ndarray:
    idx = np.zeros(deg.shape, np.int16)
    for lo, hi, n in HUES:
        idx[(deg >= lo) & (deg < hi)] = NAMES.index(n)
    return idx


NAMES = sorted({n for _, _, n in HUES})
MIN_PATCH_PX = 4
MIN_COLOUR_MM2 = 200.0      # a colour under 2 cm2 in total is photo noise, not a pour worth mixing a batch for


def read_inlay(components, image: np.ndarray, cal: PixelToMM) -> List[InlayGroup]:
    """Colour the pockets from the photo, pixel by pixel: one vine pocket carries petals of several colours, so the colour
    is read per pixel inside the pockets, and each colour's patches become that pigment's pour."""
    h, w = image.shape[:2]
    pockets = np.zeros((h, w), np.uint8)
    for c in components:
        if c.view != "front" or not c.cut:
            continue
        for pocket in c.carving:
            for poly in ([pocket] if isinstance(pocket, Polygon) else list(getattr(pocket, "geoms", []))):
                if poly.is_empty or poly.area <= 0:
                    continue
                ring = np.round(np.array([cal.to_px(x, y) for x, y in poly.exterior.coords])).astype(np.int32)
                cv2.fillPoly(pockets, [ring], 1)
                for hole in poly.interiors:
                    cv2.fillPoly(pockets, [np.round(np.array([cal.to_px(x, y) for x, y in hole.coords])).astype(np.int32)], 0)
    if not pockets.any():
        return []
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 1:] -= 128.0
    tint = np.median(lab[pockets > 0], axis=0)   # the board's own cast (a warm photo is not gold pigment)
    da, db = lab[..., 1] - tint[1], lab[..., 2] - tint[2]
    chroma = np.hypot(da, db)
    pigment = (pockets > 0) & (chroma >= MIN_CHROMA) & (lab[..., 0] >= 25)
    pigment = cv2.morphologyEx(pigment.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    which = _name_of_angle(np.degrees(np.arctan2(db, da)) % 360)
    px_mm2 = cal.sx * cal.sy
    out: List[InlayGroup] = []
    coloured = np.zeros((h, w), bool)
    for k, name in enumerate(NAMES):
        mask = pigment & (which == k)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_PATCH_PX]
        if not keep:
            continue
        sel = np.isin(labels, keep)
        coloured |= sel
        rgb = tuple(int(round(v)) for v in image[sel].mean(axis=0))
        area = round(float(sel.sum()) * px_mm2, 1)
        if area < MIN_COLOUR_MM2:
            continue
        out.append(InlayGroup(name, rgb, len(keep), area, True))
    rest = (pockets > 0) & ~cv2.dilate(coloured.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8))
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_PATCH_PX]
    if keep:
        sel = np.isin(labels, keep)
        out.append(InlayGroup(PLAIN, tuple(int(round(v)) for v in image[sel].mean(axis=0)), len(keep), round(float(sel.sum()) * px_mm2, 1), False))
    return sorted(out, key=lambda g: (not g.resin, -g.area_mm2))
