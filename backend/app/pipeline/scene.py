"""Monocular depth (Depth Anything V2 Small, Apache-2.0) and scene structure: object mask, symmetry, orientation."""
import logging
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

import cv2
import numpy as np

log = logging.getLogger(__name__)

DEPTH_FILE = "depth_anything_v2_small.onnx"
DEPTH_URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
DEPTH_SIDE = 518  # the model's native resolution (multiple of its 14 px patches)

# Orientation classes of a surface, from the depth gradient.
FRONTAL, YAW_LEFT, YAW_RIGHT, PITCH = 0, 1, 2, 3
SLOPE_MIN = 0.6           # normalised depth slope separating turned surfaces from front-facing ones
SLOPE_DOMINANCE = 2.0     # one gradient direction must dominate the other


class DepthEstimator(Protocol):
    def relative_depth(self, image_rgb: np.ndarray) -> Optional[np.ndarray]:
        """Relative inverse depth (larger = closer), HxW float32, or None if unavailable."""

    def warmup(self) -> None: ...


class OnnxDepth:
    def __init__(self, model_dir: Path, download: bool = True):
        self.path = model_dir / DEPTH_FILE
        self.download = download
        self._session = None
        self._lock = threading.Lock()

    def warmup(self) -> None:
        self._get()

    def _get(self):
        import onnxruntime as ort

        with self._lock:
            if self._session is None:
                if not self.path.exists():
                    if not self.download:
                        raise FileNotFoundError(self.path)
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    log.info("downloading depth model")
                    tmp = self.path.with_suffix(".part")
                    urllib.request.urlretrieve(DEPTH_URL, tmp)
                    tmp.rename(self.path)
                self._session = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"])
            return self._session

    def relative_depth(self, image_rgb: np.ndarray) -> Optional[np.ndarray]:
        try:
            session = self._get()
        except Exception:
            log.exception("depth model unavailable")
            return None
        h, w = image_rgb.shape[:2]
        s = DEPTH_SIDE / max(h, w)
        nh, nw = max(14, round(h * s / 14) * 14), max(14, round(w * s / 14) * 14)
        x = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        out = session.run(None, {session.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0]
        return cv2.resize(out.reshape(nh, nw).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)


@dataclass
class Scene:
    """Per-pixel evidence used to rebuild the mandir as boards."""

    depth: Optional[np.ndarray]       # relative inverse depth, larger = closer
    obj: np.ndarray                   # bool mask: the mandir only (background, wall and props removed)
    axis_x: float                     # vertical symmetry axis (image x)
    symmetry: float                   # 0..1 how mirror-symmetric the mandir is
    orientation: np.ndarray           # uint8 HxW: FRONTAL / YAW_LEFT / YAW_RIGHT / PITCH

    def depth_range(self) -> tuple:
        if self.depth is None:
            return 0.0, 1.0
        v = self.depth[self.obj]
        return float(np.percentile(v, 2)), float(np.percentile(v, 98))

    def depth_mm(self, value: float, total_depth_mm: float) -> float:
        """How far behind the frontmost surface a depth value lies, in mm (object depth << camera distance)."""
        far, near = self.depth_range()
        return float(np.clip((near - value) / max(near - far, 1e-6), 0, 1) * total_depth_mm)


def symmetry_axis(image_rgb: np.ndarray, mask: np.ndarray, depth: Optional[np.ndarray]) -> tuple:
    """Axis x maximising agreement of edges (and depth) between the left half and the mirrored right half."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return image_rgb.shape[1] / 2, 0.0
    x0, x1 = xs.min(), xs.max()
    g = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    e = cv2.GaussianBlur(e, (0, 0), 3)
    e /= max(float(e.max()), 1e-6)
    feats = [e]
    if depth is not None:
        v = depth[mask]
        feats.append((depth - np.percentile(v, 2)) / (np.ptp(v) + 1e-6))
    feat = np.concatenate(feats, axis=1)  # stacked side by side: same columns, mirrored together below
    w = image_rgb.shape[1]
    best = (-np.inf, (x0 + x1) / 2)
    for c in np.arange(x0 + 0.3 * (x1 - x0), x0 + 0.7 * (x1 - x0), 1.0):
        half = int(min(c - x0, x1 - c))
        if half < 20:
            continue
        lo, hi = int(c - half), int(c) + 1
        diffs, masks = [], []
        for k in range(len(feats)):
            a = feat[:, k * w + lo : k * w + int(c)]
            b = feat[:, k * w + hi : k * w + hi + half][:, ::-1]
            n = min(a.shape[1], b.shape[1])
            diffs.append(np.abs(a[:, :n] - b[:, :n]))
            masks.append(mask[:, lo : lo + n] | mask[:, hi : hi + n][:, ::-1])
        d = np.concatenate(diffs, 1)
        m = np.concatenate(masks, 1)
        score = -float(d[m].mean()) if m.any() else -np.inf
        if score > best[0]:
            best = (score, float(c))
    return best[1], float(np.clip(1 + best[0] * 5, 0, 1))


def orientation_map(depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    ds = cv2.GaussianBlur(depth, (0, 0), 2)
    gx = cv2.Sobel(ds, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(ds, cv2.CV_32F, 0, 1, ksize=5)
    v = depth[mask] if mask.any() else depth.ravel()
    scale = max(float(np.ptp(v)) / max(w, h) * 40, 1e-6)
    gx, gy = gx / scale, gy / scale
    out = np.full((h, w), FRONTAL, np.uint8)
    yaw = (np.abs(gx) > SLOPE_MIN) & (np.abs(gx) > SLOPE_DOMINANCE * np.abs(gy))
    pitch = (np.abs(gy) > SLOPE_MIN) & (np.abs(gy) > SLOPE_DOMINANCE * np.abs(gx))
    out[yaw & (gx < 0)] = YAW_LEFT    # nearer on its left: faces right (e.g. left door swung open)
    out[yaw & (gx > 0)] = YAW_RIGHT
    out[pitch] = PITCH
    # Majority filter: surfaces are large; remove speckle from ornament and texture.
    k = max(5, int(0.012 * max(h, w))) | 1
    votes = np.stack([cv2.blur((out == c).astype(np.float32), (k, k)) for c in range(4)])
    return votes.argmax(0).astype(np.uint8)


def object_mask(fg: Optional[np.ndarray], depth: Optional[np.ndarray], axis_x: Optional[float] = None) -> np.ndarray:
    """The mandir itself: foreground that is nearer than the wall behind it."""
    if fg is None:
        return np.ones(depth.shape, bool) if depth is not None else None
    mask = fg.copy()
    if depth is not None and mask.any():
        v = depth[mask]
        lo, hi = np.percentile(v, 1), np.percentile(v, 99)
        norm = np.clip((depth - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        t, _ = cv2.threshold(norm[mask], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        far = mask & (norm < t)
        # Far regions reaching the outside of the silhouette are wall / niche behind the mandir; far regions
        # enclosed by it are its own recessed interior (back panel) and stay.
        border = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        border[[0, -1], :] |= mask[[0, -1], :]
        border[:, [0, -1]] |= mask[:, [0, -1]]
        n, lab = cv2.connectedComponents(far.astype(np.uint8))
        touching = np.setdiff1d(np.unique(lab[border & far]), [0])
        background = np.isin(lab, touching)
        if 0 < background.sum() < 0.6 * mask.sum():
            mask &= ~cv2.dilate(background.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            # Removing the wall leaves thin slivers along its edges (niche sides, frame lines) that would read as the
            # mandir's outline: open at a scale relative to the object, keeping detail near what survives.
            xs = np.flatnonzero(mask.any(0))
            k = max(7, int(0.03 * (xs[-1] - xs[0]))) | 1 if len(xs) else 7
            opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
            mask &= cv2.dilate(opened, np.ones((k // 2 | 1, k // 2 | 1), np.uint8)).astype(bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n > 2:
        if axis_x is not None:  # props beside the mandir (lamps, vases) are separate blobs off the axis
            keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_LEFT] <= axis_x <= stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]]
        else:
            keep = []
        keep = keep or [1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
        mask = np.isin(labels, keep)
    return mask


def analyze_scene(image_rgb: np.ndarray, fg: Optional[np.ndarray], depth: Optional[np.ndarray]) -> Scene:
    base = fg if fg is not None else np.ones(image_rgb.shape[:2], bool)
    axis, _ = symmetry_axis(image_rgb, base, depth)
    obj = object_mask(fg, depth, axis)
    if obj is None:
        obj = base
    axis, sym = symmetry_axis(image_rgb, obj, depth)
    orient = orientation_map(depth, obj) if depth is not None else np.zeros(image_rgb.shape[:2], np.uint8)
    return Scene(depth=depth, obj=obj, axis_x=axis, symmetry=sym, orientation=orient)
