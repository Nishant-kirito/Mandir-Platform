import logging
import threading
from collections import OrderedDict
from typing import List, Optional, Protocol, Sequence, Tuple

import numpy as np

from .types import BoxPx

log = logging.getLogger(__name__)

EMBEDDING_CACHE_SIZE = 8
LOWRES_DUPLICATE_IOU = 0.9
MAX_DETECT_SIDE = 1024  # SAM works at 1024 px internally; detecting larger images only costs memory


Candidate = Tuple[np.ndarray, float]  # (bool HxW mask, quality score 0..1)


class Segmenter(Protocol):
    def auto_segment(
        self, key: str, image_rgb: np.ndarray, roi: BoxPx, foreground: Optional[np.ndarray] = None
    ) -> List[Candidate]:
        """Candidate part masks with quality scores, from a point grid inside the ROI (and the foreground)."""

    def segment_point(self, key: str, image_rgb: np.ndarray, point: Tuple[int, int]) -> np.ndarray:
        """Best mask (bool HxW) for a single foreground click."""

    def warmup(self) -> None: ...


class SamSegmenter:
    """Hugging Face SAM wrapper. Image embeddings are cached per key so clicks after a job are fast."""

    def __init__(
        self,
        model_id: str,
        grid_points: Tuple[int, int] = (24, 30),
        points_per_batch: int = 32,
        min_iou_score: float = 0.86,
    ):
        self.model_id = model_id
        self.grid_points = grid_points
        self.points_per_batch = points_per_batch
        self.min_iou_score = min_iou_score
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._model = None
        self._processor = None
        self._device = "cpu"
        self._embeddings: "OrderedDict[str, object]" = OrderedDict()

    def warmup(self) -> None:
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        with self._load_lock:
            if self._model is not None:
                return
            import torch
            from transformers import SamModel, SamProcessor

            from ..core.device import torch_device

            self._device = torch_device()
            log.info("loading SAM model %s on %s", self.model_id, self._device)
            self._processor = SamProcessor.from_pretrained(self.model_id)
            self._model = SamModel.from_pretrained(self.model_id).to(self._device).eval()

    def _to_device(self, inputs):
        """Move processor output to the model's device; MPS has no float64, so floats go down to float32 first."""
        import torch

        for k, v in list(inputs.items()):
            if torch.is_tensor(v) and v.dtype == torch.float64:
                inputs[k] = v.float()
        return inputs.to(self._device)

    def _embedding(self, key: str, image_rgb: np.ndarray):
        import torch
        from PIL import Image

        if key in self._embeddings:
            self._embeddings.move_to_end(key)
            return self._embeddings[key]
        inputs = self._to_device(self._processor(images=Image.fromarray(image_rgb), return_tensors="pt"))
        with torch.no_grad():
            emb = self._model.get_image_embeddings(inputs["pixel_values"])
        self._embeddings[key] = emb
        while len(self._embeddings) > EMBEDDING_CACHE_SIZE:
            self._embeddings.popitem(last=False)
        return emb

    def _decode(self, image_rgb: np.ndarray, emb, points: Sequence[Tuple[float, float]], all_levels: bool = False):
        """Low-res logits + quality per point: the best of SAM's 3 nested masks, or all 3 (detail/part/whole)."""
        import torch
        from PIL import Image

        inputs = self._to_device(self._processor(
            images=Image.fromarray(image_rgb),
            input_points=[[[list(p)] for p in points]],  # (batch=1, point_batch=N, 1 point, xy)
            return_tensors="pt",
        ))
        inputs.pop("pixel_values")
        with torch.no_grad():
            out = self._model(**inputs, image_embeddings=emb, multimask_output=True)
        scores = out.iou_scores[0]  # (N, 3)
        if all_levels:
            logits = out.pred_masks[0].flatten(0, 1)  # (N*3, 256, 256)
            scores = scores.flatten()
        else:
            best = scores.argmax(dim=1)
            idx = torch.arange(len(points))
            logits = out.pred_masks[0][idx, best]  # (N, 256, 256)
            scores = scores[idx, best]
        # Stability: how much the mask changes when the threshold moves (SAM's own quality heuristic).
        strict = (logits > 1.0).flatten(1).sum(1).float()
        loose = (logits > -1.0).flatten(1).sum(1).float().clamp(min=1)
        return logits, scores * (strict / loose), inputs

    def _upscale(self, logits, inputs) -> List[np.ndarray]:
        masks = self._processor.image_processor.post_process_masks(
            logits[None, :, None].cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
        )[0]  # (N, 1, H, W)
        return [m[0].numpy().astype(bool) for m in masks]

    def auto_segment(
        self, key: str, image_rgb: np.ndarray, roi: BoxPx, foreground: Optional[np.ndarray] = None
    ) -> List[Candidate]:
        self._ensure_loaded()
        x0, y0, x1, y1 = roi
        cols, rows = self.grid_points
        xs = np.linspace(x0, x1, cols + 2)[1:-1]
        ys = np.linspace(y0, y1, rows + 2)[1:-1]
        points = [(float(x), float(y)) for y in ys for x in xs]
        if foreground is not None:  # never prompt on the wall or curtains
            h, w = foreground.shape
            points = [(x, y) for x, y in points if foreground[min(int(y), h - 1), min(int(x), w - 1)]]

        import torch

        masks: List[Candidate] = []
        seen: list = []
        with self._infer_lock:
            emb = self._embedding(key, image_rgb)
            for i in range(0, len(points), self.points_per_batch):
                batch = points[i : i + self.points_per_batch]
                logits, scores, inputs = self._decode(image_rgb, emb, batch, all_levels=True)
                # Cheap low-res de-duplication before upscaling (neighbouring grid points find the same part).
                keep = []
                for k in (scores >= self.min_iou_score).nonzero().flatten().tolist():
                    low = (logits[k] > 0).flatten()
                    area = int(low.sum())
                    if area < 4:
                        continue
                    if seen:
                        stack = torch.stack(seen)
                        inter = (stack & low).sum(1)
                        union = stack.sum(1) + area - inter
                        if bool(((inter / union.clamp(min=1)) > LOWRES_DUPLICATE_IOU).any()):
                            continue
                    seen.append(low)
                    keep.append(k)
                if keep:
                    keep_t = torch.tensor(keep)
                    masks.extend(zip(self._upscale(logits[keep_t], inputs), scores[keep_t].tolist()))
        return masks

    def segment_point(self, key: str, image_rgb: np.ndarray, point: Tuple[int, int]) -> np.ndarray:
        self._ensure_loaded()
        with self._infer_lock:
            emb = self._embedding(key, image_rgb)
            logits, _, inputs = self._decode(image_rgb, emb, [(float(point[0]), float(point[1]))])
            return self._upscale(logits, inputs)[0]
