"""Zero-shot recognition of motifs and jaali patterns on board crops (CLIP ViT-L/14, MIT licence).

ViT-L/14 is needed: the base models mistake stylised line-art (a peacock cut-out) for Om or swastika. Boards are
recognised after unwarping to front-on, and padded to a square so CLIP's centre crop keeps the whole board."""
import logging
import threading
from typing import Dict, List, Optional, Protocol

import numpy as np

log = logging.getLogger(__name__)

CLIP_ID = "openai/clip-vit-large-patch14"

MOTIF_PROMPTS = {
    "om": "the Hindu Om (Aum) symbol",
    "swastika": "a Hindu swastika symbol",
    "ganesha": "the elephant-headed god Ganesha",
    "peacock": "a peacock bird with a long flowing tail",
    "kalash": "a kalash pot with mango leaves and coconut",
    "lotus": "a lotus flower",
    "bell": "hanging brass temple bells",
    "none": "a blank panel",
}
PATTERN_PROMPTS = {
    "plain": "a photo of a plain blank surface",
    "grid": "a photo of a square grid lattice",
    "diamond": "a photo of a diagonal criss-cross lattice",
    "flower": "a photo of a repeating floral lattice",
    "mandala": "a photo of a round mandala with rings of petals",
    "figure": "a photo of a single large figure",
}


class Recognizer(Protocol):
    def classify(self, crop_rgb: np.ndarray, prompts: Dict[str, str]) -> Dict[str, float]:
        """Probability of each prompt key for the crop (sums to 1)."""

    def warmup(self) -> None: ...


class ClipRecognizer:
    def __init__(self, model_id: str = CLIP_ID):
        self.model_id = model_id
        self._model = None
        self._processor = None
        self._failed = False
        self._lock = threading.Lock()

    def warmup(self) -> None:
        self._get()

    def _get(self):
        with self._lock:
            if self._model is None:
                from transformers import CLIPModel, CLIPProcessor

                from ..core.device import torch_device

                self._model = CLIPModel.from_pretrained(self.model_id).to(torch_device()).eval()
                self._processor = CLIPProcessor.from_pretrained(self.model_id)
            return self._model, self._processor

    def classify(self, crop_rgb: np.ndarray, prompts: Dict[str, str]) -> Dict[str, float]:
        import torch
        from PIL import Image

        if crop_rgb.size == 0 or min(crop_rgb.shape[:2]) < 8:
            return {}
        if self._failed:
            return {}
        try:
            model, processor = self._get()
        except Exception:
            log.exception("recognition model unavailable; continuing without motif recognition")
            self._failed = True
            return {}
        keys = list(prompts)
        inputs = processor(text=[prompts[k] for k in keys], images=Image.fromarray(square(crop_rgb)), return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            probs = model(**inputs).logits_per_image.softmax(-1)[0].cpu().numpy()
        return {k: float(p) for k, p in zip(keys, probs)}


    def classify_many(self, crops: List[np.ndarray], prompts: Dict[str, str], batch: int = 16) -> List[Dict[str, float]]:
        """classify() for many crops with one text encoding and batched image encoding."""
        import torch
        from PIL import Image

        out: List[Dict[str, float]] = [{} for _ in crops]
        if self._failed or not crops:
            return out
        try:
            model, processor = self._get()
        except Exception:
            log.exception("recognition model unavailable; continuing without motif recognition")
            self._failed = True
            return out
        keys = list(prompts)
        valid = [i for i, c in enumerate(crops) if c.size and min(c.shape[:2]) >= 8]
        with torch.no_grad():
            text = processor(text=[prompts[k] for k in keys], return_tensors="pt", padding=True).to(model.device)
            text_emb = model.get_text_features(**text)
            text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
            for s in range(0, len(valid), batch):
                idx = valid[s : s + batch]
                pix = processor(images=[Image.fromarray(square(crops[i])) for i in idx], return_tensors="pt").to(model.device)
                img_emb = model.get_image_features(**pix)
                img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
                probs = (model.logit_scale.exp() * img_emb @ text_emb.T).softmax(-1).cpu().numpy()
                for i, row in zip(idx, probs):
                    out[i] = {k: float(p) for k, p in zip(keys, row)}
        return out


def _embed_images(self, crops: List[np.ndarray], batch: int = 16) -> Optional[np.ndarray]:
    """L2-normalised CLIP image embeddings, one row per crop (None if the model is unavailable)."""
    import torch
    from PIL import Image

    if self._failed or not crops:
        return None
    try:
        model, processor = self._get()
    except Exception:
        log.exception("recognition model unavailable")
        self._failed = True
        return None
    rows = []
    with torch.no_grad():
        for s in range(0, len(crops), batch):
            pix = processor(images=[Image.fromarray(square(c)) for c in crops[s : s + batch]], return_tensors="pt").to(model.device)
            emb = model.get_image_features(**pix)
            rows.append((emb / emb.norm(dim=-1, keepdim=True)).cpu().numpy())
    return np.vstack(rows)


ClipRecognizer.embed_images = _embed_images


def square(img: np.ndarray) -> np.ndarray:
    """Pad to a square with the board's median colour (CLIP would otherwise centre-crop tall boards)."""
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.empty((s, s, 3), np.uint8)
    out[:] = np.median(img.reshape(-1, 3), 0).astype(np.uint8)
    out[(s - h) // 2 : (s - h) // 2 + h, (s - w) // 2 : (s - w) // 2 + w] = img
    return out


def best(scores: Dict[str, float]) -> Optional[tuple]:
    if not scores:
        return None
    k = max(scores, key=scores.get)
    return k, scores[k]
