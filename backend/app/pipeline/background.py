"""Separates the mandir from its surroundings (walls, curtains, floor) before any part detection."""
import logging
import threading
import urllib.request
from pathlib import Path
from typing import Optional, Protocol

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Two complementary salient-object models (both Apache-2.0, distributed via the rembg project):
# U²-Net is robust on cluttered rooms, IS-Net traces fine silhouettes (finials, peacocks). Their union,
# with holes filled, gives the object's full silhouette (niches and openings belong to the mandir).
MODELS = {
    "u2net": ("u2net.onnx", 320, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "isnet": ("isnet-general-use.onnx", 1024, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0)),
}
BASE_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
MIN_FOREGROUND_FRACTION = 0.05


class ForegroundExtractor(Protocol):
    def silhouette(self, image_rgb: np.ndarray) -> Optional[np.ndarray]:
        """Bool HxW mask of the mandir, or None if it could not be separated reliably."""

    def warmup(self) -> None: ...


class SaliencyForeground:
    def __init__(self, model_dir: Path, download: bool = True):
        self.model_dir = model_dir
        self.download = download
        self._sessions: dict = {}
        self._lock = threading.Lock()

    def warmup(self) -> None:
        for name in MODELS:
            self._session(name)

    def _session(self, name: str):
        import onnxruntime as ort

        with self._lock:
            if name in self._sessions:
                return self._sessions[name]
            filename = MODELS[name][0]
            path = self.model_dir / filename
            if not path.exists():
                if not self.download:
                    raise FileNotFoundError(path)
                self.model_dir.mkdir(parents=True, exist_ok=True)
                log.info("downloading background model %s", filename)
                tmp = path.with_suffix(".part")
                urllib.request.urlretrieve(BASE_URL + filename, tmp)
                tmp.rename(path)
            self._sessions[name] = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            return self._sessions[name]

    def _predict(self, name: str, image: np.ndarray) -> np.ndarray:
        _, size, mean, std = MODELS[name]
        session = self._session(name)
        x = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        x /= max(float(x.max()), 1e-6)
        x = (x - np.array(mean, np.float32)) / np.array(std, np.float32)
        out = session.run(None, {session.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0, 0]
        out = (out - out.min()) / (out.max() - out.min() + 1e-8)
        return cv2.resize(out, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

    def silhouette(self, image_rgb: np.ndarray) -> Optional[np.ndarray]:
        try:
            probs = [self._predict(name, image_rgb) for name in MODELS]
        except Exception:
            log.exception("background removal unavailable; using the whole photo")
            return None
        return silhouette_from_probabilities(probs, image_rgb.shape[:2])


def silhouette_from_probabilities(probs, shape) -> Optional[np.ndarray]:
    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    for p in probs:
        mask |= (p > 0.5).astype(np.uint8)
    k = max(3, int(0.01 * max(h, w))) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    largest = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    contours, _ = cv2.findContours(largest.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros((h, w), np.uint8)
    cv2.drawContours(filled, contours, -1, 1, -1)
    if filled.mean() < MIN_FOREGROUND_FRACTION:
        return None
    return filled.astype(bool)


def mask_bbox(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
