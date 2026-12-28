from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np

from .types import BoxPx


def find_subject_bbox(image_rgb: np.ndarray) -> BoxPx:
    """Estimate the mandir's bounding box from edge density, ignoring stray edges at the extremes."""
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    ys, xs = np.nonzero(edges)
    if len(xs) < 50:
        return (0, 0, w, h)
    x0, x1 = np.percentile(xs, [1, 99]).astype(int)
    y0, y1 = np.percentile(ys, [1, 99]).astype(int)
    if (x1 - x0) < 0.1 * w or (y1 - y0) < 0.1 * h:
        return (0, 0, w, h)
    return (int(x0), int(y0), int(x1), int(y1))


def band_boxes(subject: BoxPx, bands: Sequence[Sequence[float]]) -> List[BoxPx]:
    x0, y0, x1, y1 = subject
    height = y1 - y0
    return [(x0, int(y0 + a * height), x1, int(y0 + b * height)) for a, b in bands]


@dataclass(frozen=True)
class PixelToMM:
    """Maps the subject's pixel bounding box onto the requested width × height (mm), flipping y to point up."""

    subject: BoxPx
    width_mm: float
    height_mm: float

    @property
    def sx(self) -> float:
        return self.width_mm / max(self.subject[2] - self.subject[0], 1)

    @property
    def sy(self) -> float:
        return self.height_mm / max(self.subject[3] - self.subject[1], 1)

    def point(self, x: float, y: float) -> Tuple[float, float]:
        x0, _, _, y1 = self.subject
        return ((x - x0) * self.sx, (y1 - y) * self.sy)

    def to_px(self, x_mm: float, y_mm: float) -> Tuple[float, float]:
        """Inverse of point(): design millimetres back to photo pixels."""
        x0, _, _, y1 = self.subject
        return (x0 + x_mm / self.sx, y1 - y_mm / self.sy)

    def points(self, pts: Iterable[Tuple[float, float]]) -> List[Tuple[float, float]]:
        return [self.point(x, y) for x, y in pts]
