import io
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import pytest
from PIL import Image

from app.core.config import Settings

W, H = 400, 600
# Ground-truth parts of the synthetic mandir (x0, y0, x1, y1).
PARTS: Dict[str, Tuple[int, int, int, int]] = {
    "crown": (40, 30, 360, 70),
    "pillar_left": (50, 70, 85, 470),
    "pillar_right": (315, 70, 350, 470),
    "shelf_left": (85, 220, 150, 236),
    "shelf_right": (250, 220, 315, 236),
    "back_panel": (150, 90, 250, 450),
    "lattice": (155, 200, 245, 380),
    "motif": (176, 236, 229, 349),
    "inlay": (155, 100, 245, 196),  # region of coloured dots above the jaali  # solid centre of the jaali (like the Om glyph inside its ring)
    "drawer_left": (50, 490, 195, 570),
    "drawer_right": (205, 490, 350, 570),
}


def make_mandir_image() -> np.ndarray:
    img = np.full((H, W, 3), 245, np.uint8)
    wood = (95, 60, 35)
    for name in ("crown", "pillar_left", "pillar_right", "shelf_left", "shelf_right", "drawer_left", "drawer_right"):
        x0, y0, x1, y1 = PARTS[name]
        cv2.rectangle(img, (x0, y0), (x1, y1), wood, -1)
    x0, y0, x1, y1 = PARTS["back_panel"]
    cv2.rectangle(img, (x0, y0), (x1, y1), (225, 225, 220), -1)
    for row, y in enumerate(range(205, 380, 15)):  # ring of small holes around a solid motif
        for col, x in enumerate(range(160, 245, 15)):
            if 1 <= col <= 4 and 2 <= row <= 9:
                continue
            cv2.rectangle(img, (x, y), (x + 9, y + 9), (25, 15, 10), -1)  # see-through hole: shadow behind
    for y in range(110, 190, 18):  # coloured inlay on the back panel: surface decoration, not cut-through
        for x in range(165, 240, 18):
            cv2.circle(img, (x, y), 5, (40, 110, 40), -1)
    for x0 in (100, 260):  # isolated drawer handles must not become jaali
        cv2.rectangle(img, (x0, 525), (x0 + 40, 533), (200, 200, 200), 2)
    return img


def rect_mask(box: Tuple[int, int, int, int]) -> np.ndarray:
    m = np.zeros((H, W), bool)
    x0, y0, x1, y1 = box
    m[y0:y1, x0:x1] = True
    return m


class FakeSegmenter:
    """Returns the ground-truth part masks (plus duplicates and junk) instead of running SAM."""

    def __init__(self, parts: Sequence[str] = tuple(p for p in PARTS if p not in ("motif", "inlay"))):
        self.parts = list(parts)
        self.calls: List[str] = []

    def warmup(self) -> None:
        pass

    def auto_segment(self, key, image_rgb, roi, foreground=None):
        self.calls.append("auto")
        masks = [rect_mask(PARTS[p]) for p in self.parts]
        masks.append(rect_mask(PARTS["crown"]))  # duplicate from a second grid point
        masks.append(rect_mask((60, 300, 64, 304)))  # tiny junk
        if "lattice" in self.parts:
            masks.append(rect_mask(PARTS["motif"]))  # larger than a fragment, but already covered by jaali vectors
        return masks

    def segment_point(self, key, image_rgb, point):
        self.calls.append("point")
        x, y = point
        for name in ("lattice", "shelf_left", "shelf_right", "drawer_left", "drawer_right", "crown",
                     "pillar_left", "pillar_right", "back_panel"):
            x0, y0, x1, y1 = PARTS[name]
            if x0 <= x < x1 and y0 <= y < y1:
                return rect_mask(PARTS[name])
        return np.zeros((H, W), bool)


def encode(img: np.ndarray, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        output_dir=tmp_path, preload_model=False, background_removal=False, max_upload_bytes=2 * 1024 * 1024,
        depth_estimation=False, recognition=False, vlm_inventory=False, default_source="trace",
    )
