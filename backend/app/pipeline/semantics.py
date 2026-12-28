"""Semantic labels for detected parts: what a part *is*, from how it looks, not just where it sits.

The geometric rules in parts.classify only recognise clean rectangles (a pillar must be tall and narrow, a drawer must
be low on the mandir ...). Anything else, such as a niche with a deity, a carved arch or a statue, falls through to the
generic "panel". Here every generic part is shown to CLIP against a mandir vocabulary and takes the matching label when
the model is confident and the part's shape is plausible for that label.

Only parts the rules left as "panel" are changed; a rule-based label is never overridden."""
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..design.recognize import Recognizer

MIN_CONFIDENCE = 0.5     # CLIP probability the winning description needs
MIN_MARGIN = 0.15        # ...and its lead over the runner-up
MIN_CROP_PX = 24
CROP_PAD = 0.06

# key -> (CLIP description, PartLabel value). Several descriptions can map to the same label; the generic ones keep
# "panel" so a part that is merely ornate is not forced into a specific role.
VOCABULARY: Dict[str, Tuple[str, str]] = {
    "pillar": ("a photo of a carved column of a temple, tall and narrow", "pillar"),
    "deity": ("a photo of a small statue of a Hindu god or goddess seated in a niche", "opening"),  # deities are skipped: shown, never cut
    "elephant": ("a photo of an elephant statue", "ornament"),
    "peacock": ("a photo of a colourful peacock bird", "ornament"),
    "bell": ("a photo of a hanging brass temple bell", "ornament"),
    "drawer": ("a photo of a drawer front with a small knob", "drawer_front"),
    "shelf": ("a photo of a narrow horizontal shelf or ledge", "shelf"),
    "back": ("a photo of a large plain wall panel at the back of a temple", "back_panel"),
    "crown": ("a photo of the pointed carved crown at the top of a temple", "crown"),
    "arch": ("a photo of an ornate carved arch frame", "valance"),
    "scroll": ("a photo of carved floral scroll work", "scroll"),
    "border": ("a photo of a narrow inlaid floral border strip", "border"),
    "board": ("a photo of a plain decorative marble board", "panel"),
}

# Shape sanity per label, on the part's bounding box (width / height, share of the mandir's height, centre height).
def _plausible(label: str, aspect: float, height_share: float, centre_y: float) -> bool:
    if label == "pillar":
        return height_share > 0.25 and aspect < 0.5
    if label == "shelf":
        return aspect > 2.5 and height_share < 0.1
    if label == "drawer_front":
        return centre_y > 0.7
    if label == "back_panel":
        return height_share > 0.3
    if label == "crown":
        return centre_y < 0.3
    if label == "valance":
        return aspect > 1.5
    if label == "border":
        return aspect > 2.5 or aspect < 0.4
    return True


def part_crop(image_rgb: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
    """Bounding-box crop of a part with everything outside it replaced by the part's median colour."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    h, w = mask.shape
    pad_x, pad_y = int(CROP_PAD * (xs.max() - xs.min() + 1)), int(CROP_PAD * (ys.max() - ys.min() + 1))
    x0, x1 = max(xs.min() - pad_x, 0), min(xs.max() + pad_x + 1, w)
    y0, y1 = max(ys.min() - pad_y, 0), min(ys.max() + pad_y + 1, h)
    if min(x1 - x0, y1 - y0) < MIN_CROP_PX:
        return None
    crop = image_rgb[y0:y1, x0:x1].copy()
    inside = cv2.dilate(mask[y0:y1, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    crop[~inside] = np.median(image_rgb[mask], axis=0).astype(np.uint8)
    return crop


def classify_many(recognizer: Recognizer, crops: Sequence[np.ndarray], prompts: Dict[str, str]) -> List[Dict[str, float]]:
    """Batched when the recogniser supports it (one image-encoder pass for all crops), otherwise one call per crop."""
    batch = getattr(recognizer, "classify_many", None)
    if batch is not None:
        return batch(list(crops), prompts)
    return [recognizer.classify(c, prompts) for c in crops]


JAALI_PROMPTS = {
    "jaali": "a pierced jaali lattice screen, a carved stone grille with see-through holes",
    "inlay": "a marble column with colourful floral inlay",
    "plain": "a plain smooth marble surface",
    "carving": "relief carving on marble",
}
JAALI_MIN_PROB = 0.5
JAALI_MIN_ASPECT = 3.0   # height / width of the strips checked: a pierced screen beside a pillar. Wider panels are marked by the user.
JAALI_PAD_PX = 6


def find_jaali_strips(image_rgb: np.ndarray, masks: Sequence[np.ndarray], labels: Sequence[str],
                      recognizer: Optional[Recognizer]) -> List[str]:
    """Tall narrow parts still labelled "panel" that look like a pierced screen become jaali_insert.

    Judged on the raw photo around the strip, in chunks (padded to a square a 30 px strip is a sliver), against only the things it
    is confused with (floral inlay, plain marble, relief carving): in the full part vocabulary the signal drowns. Returns a new list."""
    out = list(labels)
    if recognizer is None:
        return out
    H, W = image_rgb.shape[:2]
    todo, crops = [], []
    for i, (m, label) in enumerate(zip(masks, labels)):
        if label != "panel" or not m.any():
            continue
        ys, xs = np.nonzero(m)
        w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if h < JAALI_MIN_ASPECT * w or w < 12:
            continue
        crop = image_rgb[max(ys.min() - JAALI_PAD_PX, 0):min(ys.max() + 1 + JAALI_PAD_PX, H),
                         max(xs.min() - JAALI_PAD_PX, 0):min(xs.max() + 1 + JAALI_PAD_PX, W)]
        todo.append(i)
        crops.append(crop)
    for i, scores in zip(todo, classify_parts(recognizer, crops, JAALI_PROMPTS)):
        if scores and scores["jaali"] >= JAALI_MIN_PROB:
            out[i] = "jaali_insert"
    return out


STRIP_ASPECT = 3.0   # a crop taller than this many widths is classified in chunks (padded to a square it is a sliver CLIP misreads)


def _chunks(crop: np.ndarray) -> List[np.ndarray]:
    h, w = crop.shape[:2]
    if h <= STRIP_ASPECT * w:
        return [crop]
    step = 2 * w
    return [crop[i:i + step] for i in range(0, h - step // 2, step) if crop[i:i + step].shape[0] >= w]


def classify_parts(recognizer: Recognizer, crops: Sequence[np.ndarray], prompts: Dict[str, str]) -> List[Dict[str, float]]:
    """classify_many, but a tall narrow strip is judged from chunks of itself (their scores averaged)."""
    pieces = [_chunks(c) for c in crops]
    flat = [c for ps in pieces for c in ps]
    scored = classify_many(recognizer, flat, prompts)
    out, k = [], 0
    for ps in pieces:
        group = [s for s in scored[k:k + len(ps)] if s]
        k += len(ps)
        out.append({key: float(np.mean([g[key] for g in group])) for key in prompts} if group else {})
    return out


def refine_labels(
    image_rgb: np.ndarray, masks: Sequence[np.ndarray], labels: Sequence[str], roi: Tuple[int, int, int, int],
    recognizer: Optional[Recognizer],
) -> List[str]:
    """Upgrade generic "panel" labels using what each part looks like. Returns a new list."""
    out = list(labels)
    if recognizer is None:
        return out
    x0, y0, x1, y1 = roi
    H = max(y1 - y0, 1)
    todo: List[int] = []
    crops: List[np.ndarray] = []
    for i, (m, label) in enumerate(zip(masks, labels)):
        if label != "panel":
            continue
        crop = part_crop(image_rgb, m)
        if crop is not None:
            todo.append(i)
            crops.append(crop)
    if not crops:
        return out
    prompts = {k: text for k, (text, _) in VOCABULARY.items()}
    for i, scores in zip(todo, classify_many(recognizer, crops, prompts)):
        if not scores:
            continue
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        (key, p1), p2 = ranked[0], (ranked[1][1] if len(ranked) > 1 else 0.0)
        label = VOCABULARY[key][1]
        if label == "panel" or p1 < MIN_CONFIDENCE or p1 - p2 < MIN_MARGIN:
            continue
        ys, xs = np.nonzero(masks[i])
        w_px, h_px = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if _plausible(label, w_px / max(h_px, 1), h_px / H, ((ys.min() + ys.max()) / 2 - y0) / H):
            out[i] = label
    return out


WALL_PROMPTS = {
    "wall": "an arched niche or alcove painted on the wall of a room behind a piece of furniture",
    "mandir": "the carved crown or upper part of a temple mandir, a part of the furniture",
    "other": "a wooden cabinet",
}
WALL_MIN_PROB = 0.6
WALL_MAX_LINE_FILL = 0.2   # share of its bounding box a wide top part fills when it is only an arc
WALL_MIN_SOLIDITY = 0.5   # a wall arch is a solid blob; a ring-shaped frame around an opening is part of the mandir
WALL_MIN_WIDTH = 0.4      # of the subject: a wall arch spans the whole piece
WALL_MAX_CENTRE_Y = 0.4   # ...and sits in the upper part of the frame


def _solid(mask: np.ndarray) -> float:
    from .parts import _solidity_ignoring_small_holes

    return _solidity_ignoring_small_holes(mask)


def drop_wall_parts(image_rgb: np.ndarray, masks: Sequence[np.ndarray], roi: Tuple[int, int, int, int],
                    recognizer: Optional[Recognizer]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Remove wide parts high in the frame that CLIP reads as a niche or arch on the room's wall, not part of the mandir.

    The saliency mask often includes the architecture behind a mandir. Depth cannot tell it apart (a recessed back panel is
    as far away), but what it looks like can, together with where it stands (above the mandir's body). Returns (kept masks, dropped masks)."""
    if recognizer is None:
        return list(masks), []
    x0, y0, x1, y1 = roi
    W, H = max(x1 - x0, 1), max(y1 - y0, 1)
    # Wall architecture stands *above* the mandir's own body. A lacy valance or a canopy frame lies inside the structure, below
    # the top of its parts, however much CLIP's "arch on a wall" prompt likes the shape. Body top: the median top of the parts.
    tops = [float(np.nonzero(m.any(axis=1))[0].min()) for m in masks if m.any()]
    body_top = float(np.median(tops)) if tops else float(y0)
    todo, crops, thin = [], [], set()
    for i, m in enumerate(masks):
        ys, xs = np.nonzero(m)
        if not len(xs) or (xs.max() - xs.min() + 1) / W < WALL_MIN_WIDTH or ((ys.min() + ys.max()) / 2 - y0) / H > WALL_MAX_CENTRE_Y:
            continue
        if (ys.min() + ys.max()) / 2 >= body_top:
            continue   # not above the body: inside the mandir, never wall
        if m.sum() / ((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)) < WALL_MAX_LINE_FILL:
            thin.add(i)   # a thin arc across the top (the outline of an arch on the wall): no figure or board looks like that
            continue
        crop = part_crop(image_rgb, m) if _solid(m) >= WALL_MIN_SOLIDITY else None
        if crop is not None:
            todo.append(i)
            crops.append(crop)
    drop = thin | {
        i for i, s in zip(todo, classify_many(recognizer, crops, WALL_PROMPTS)) if s.get("wall", 0.0) >= WALL_MIN_PROB
    }
    return [m for i, m in enumerate(masks) if i not in drop], [m for i, m in enumerate(masks) if i in drop]
