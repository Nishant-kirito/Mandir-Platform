"""Depth in the design: apply a user's per-board placement, and estimate a board's setback from the photo's depth map.

A mandir is a stack of boards at different depths (pillars and drawers at the front, the back panel far behind, a valance in
between). The template gives each role a default; the photo may disagree, and the 3D view is only as faithful as these
numbers. Two tools: `apply_depth_overrides` puts a user's (or an accepted suggestion's) z and thickness on the design's
boards, and `estimate_board_depths` reads each board's setback from the monocular depth map, as a *suggestion*: a single
photo's depth is approximate, so nothing is changed unless the user accepts it."""
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely.geometry import Polygon

from ..pipeline.calibration import PixelToMM
from ..pipeline.parts import normalised_depth
from ..schemas import BoardDepth
from .template import Component, Design

SUGGEST_MIN_DIFF_MM = 25.0     # a suggestion closer than this to the current setback is not worth showing
SUGGEST_MIN_CONFIDENCE = 0.3   # below this the depth map says too little about the board to offer a number
FRONT_ROLES = ("drawer", "pillar", "counter", "plinth", "tier", "canopy", "valance")   # boards that define the front plane
MIN_ANCHOR_GAP = 0.08          # normalised depth between the front plane and the back panel needed to scale by them
MAX_CONFIDENCE = 0.6           # a monocular depth map on white marble is never better than this
MIN_REGION_PX = 80
SPREAD_FOR_ZERO_CONFIDENCE = 0.3
TWIN_SUFFIX = "_twin"


def override_for(design: Design, key: str):
    ovs = design.params.depth_overrides
    return ovs.get(key) or (ovs.get(key[: -len(TWIN_SUFFIX)]) if key.endswith(TWIN_SUFFIX) else None)


def apply_depth_overrides(design: Design) -> Design:
    """Set z / thickness on the boards the user has placed. A mirrored twin follows its original."""
    if not design.params.depth_overrides:
        return design
    for c in design.components:
        ov = override_for(design, c.key)
        if ov is None:
            continue
        if ov.z_mm is not None:
            c.z_mm = float(ov.z_mm)
        if ov.depth_mm is not None:
            c.depth_mm = float(ov.depth_mm)
    return design


def _region_px(c: Component, cal: PixelToMM, hw: Tuple[int, int]) -> np.ndarray:
    m = np.zeros(hw, np.uint8)
    for poly in ([c.outline] if isinstance(c.outline, Polygon) else list(c.outline.geoms)):
        cv2.fillPoly(m, [np.round(np.array([cal.to_px(x, y) for x, y in poly.exterior.coords])).astype(np.int32)], 1)
    return cv2.erode(m, np.ones((7, 7), np.uint8)).astype(bool)


def estimate_board_depths(design: Design, depth: Optional[np.ndarray], frame_px: Sequence[float], silhouette: Optional[np.ndarray],
                          hw: Tuple[int, int]) -> Dict[str, Tuple[float, float]]:
    """{board key: (suggested z_mm, confidence)} from the depth map. The nearest thing in the photo is at z = 0 and the
    farthest at the full inner depth; each board takes the median depth of its own region. Boards whose region is too small or
    too uneven to read are left out."""
    if depth is None:
        return {}
    p = design.params
    d = cv2.resize(depth.astype(np.float32), (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR) if depth.shape != hw else depth.astype(np.float32)
    region = silhouette if silhouette is not None and silhouette.any() else np.ones(hw, bool)
    norm = np.clip(normalised_depth(d, region), 0.0, 1.0)
    cal = PixelToMM(tuple(frame_px), p.width_mm, p.height_mm)
    reach = max(p.depth_mm - p.thickness_mm, 1.0)
    cal_boards = [c for c in design.components if c.view == "front" and c.role != "reference" and not c.key.endswith(TWIN_SUFFIX)]
    median: Dict[str, Tuple[float, float, float]] = {}      # key -> (median depth, spread, region px)
    for c in cal_boards:
        m = _region_px(c, cal, hw)
        if int(m.sum()) >= MIN_REGION_PX:
            vals = norm[m]
            median[c.key] = (float(np.median(vals)), float(np.std(vals)), float(m.sum()))
    # Anchors: the front plane is where the drawers / pillars / canopy sit, the far plane is the back panel. (The nearest pixel in
    # the photo is no anchor: open doors reach toward the camera and would push every board back.)
    fronts = [median[c.key][0] for c in cal_boards if c.role in FRONT_ROLES and c.key in median]
    backs = [median[c.key][0] for c in cal_boards if c.role == "back" and c.key in median]
    d_front = float(np.median(fronts)) if fronts else None
    d_back = float(np.median(backs)) if backs else None
    if d_front is None or d_back is None or d_front - d_back < MIN_ANCHOR_GAP:
        return {}
    out: Dict[str, Tuple[float, float]] = {}
    for key, (d_med, spread, px) in median.items():
        z = -float(np.clip((d_front - d_med) / (d_front - d_back), 0.0, 1.1)) * reach
        conf = MAX_CONFIDENCE * max(0.0, 1.0 - spread / SPREAD_FOR_ZERO_CONFIDENCE) * min(1.0, px / 3000.0)
        out[key] = (round(z, 1), round(conf, 2))
    return out


def board_depths(design: Design, suggestions: Dict[str, Tuple[float, float]]) -> List[BoardDepth]:
    """The boards a user can place, with the current and suggested depth of each."""
    out = []
    for c in design.components:
        if c.view != "front" or c.role == "reference" or not c.cut or c.key.endswith(TWIN_SUFFIX):
            continue
        sug = suggestions.get(c.key)
        show = sug is not None and sug[1] >= SUGGEST_MIN_CONFIDENCE and abs(sug[0] - c.z_mm) >= SUGGEST_MIN_DIFF_MM
        out.append(BoardDepth(key=c.key, name=c.name, role=c.role, z_mm=round(c.z_mm, 1), depth_mm=round(c.depth_mm or design.params.thickness_mm, 1),
                              suggested_z_mm=sug[0] if show else None, suggestion_confidence=sug[1] if show else None,
                              overridden=c.key in design.params.depth_overrides))
    return out
