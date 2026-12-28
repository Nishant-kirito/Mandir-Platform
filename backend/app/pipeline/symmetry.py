"""Mirror symmetry: pair parts across the mandir's axis and make each pair exact mirror images."""
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .parts import clean_mask

PAIR_MIN_IOU = 0.45          # a part and the mirror image of its partner must overlap this much
SELF_MIN_IOU = 0.6           # a part this similar to its own mirror is centred on the axis
SYNTH_MIN_SYMMETRY = 0.7     # only invent a missing mirror partner in clearly symmetric mandirs
SYNTH_MAX_OVERLAP = 0.3      # ...and only where the mirrored spot is not already taken by another part
OBJECT_MIRROR_TOL_FRACTION = 0.02
SPLIT_MIN_SYMMETRY = 0.7     # carve a missing twin out of a bigger part only in clearly symmetric mandirs
SPLIT_MIN_COVER = 0.6        # the mirrored part must lie at least this much inside the part it is carved from
SPLIT_MIN_RATIO = 1.5        # ...which must be clearly bigger than the twin (otherwise it is a different part)
SPLIT_MIN_REST = 0.2         # ...and keep at least this share of itself afterwards


def mirror(mask: np.ndarray, axis_x: float) -> np.ndarray:
    h, w = mask.shape
    M = np.float32([[-1, 0, 2 * axis_x], [0, 1, 0]])
    return cv2.warpAffine(mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST).astype(bool)


def _sdf(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    return cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) - cv2.distanceTransform(m, cv2.DIST_L2, 5)


def average_shape(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shape halfway between two masks (signed-distance average), not their union or intersection."""
    return (_sdf(a) + _sdf(b)) / 2 < 0


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    return inter / max(int(a.sum()) + int(b.sum()) - inter, 1)


def symmetric_object(obj: np.ndarray, axis_x: float) -> np.ndarray:
    """Keep only what has a mirror counterpart: lamps, vases and one-sided wall features drop out."""
    h, w = obj.shape
    k = max(3, int(OBJECT_MIRROR_TOL_FRACTION * max(h, w))) | 1
    tol = cv2.dilate(mirror(obj, axis_x).astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    sym = obj & tol
    n, labels, stats, _ = cv2.connectedComponentsWithStats(sym.astype(np.uint8))
    if n <= 1:
        return obj
    on_axis = [i for i in range(1, n) if stats[i, cv2.CC_STAT_LEFT] <= axis_x <= stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]]
    keep = on_axis or [1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    return np.isin(labels, keep)


def _split_by_mirror(
    masks: List[np.ndarray], partner: List[Optional[int]], axis_x: float, region: Optional[np.ndarray]
) -> None:
    """Cut the missing twin out of a larger part (in place).

    Colour-based merging happily fuses one side of a symmetric structure into a big neighbour (a canopy half into the
    back panel). If an unpaired part's mirror image lies mostly inside one much larger part, that region is the part's
    twin: carve it out as its own part, provided what remains of the big part is still substantial."""
    for i in sorted(range(len(masks)), key=lambda k: int(masks[k].sum())):
        if partner[i] is not None or not masks[i].any():
            continue
        twin = mirror(masks[i], axis_x)
        if region is not None:
            twin &= region
        twin_area = int(twin.sum())
        if twin_area < 0.5 * masks[i].sum():  # mirrored off the image / outside the mandir
            continue
        best = None
        for j in range(len(masks)):
            if j == i or partner[j] is not None:
                continue
            inter = int((twin & masks[j]).sum())
            if inter >= SPLIT_MIN_COVER * twin_area and masks[j].sum() >= SPLIT_MIN_RATIO * twin_area:
                if best is None or inter > best[0]:
                    best = (inter, j)
        if best is None:
            continue
        j = best[1]
        carved = clean_mask(twin & masks[j])
        rest = clean_mask(masks[j] & ~twin) if carved is not None else None
        if carved is None or rest is None or rest.sum() < SPLIT_MIN_REST * masks[j].sum():
            continue
        masks[j] = rest
        masks.append(carved)
        partner.append(i)
        partner[i] = len(masks) - 1


def symmetrize(
    masks: List[np.ndarray], axis_x: float, symmetry: float, region: Optional[np.ndarray] = None
) -> Tuple[List[np.ndarray], List[Optional[int]]]:
    """Returns (masks, partner) with mirror pairs averaged into exact mirrors and missing partners synthesised.

    partner[i] is the index of i's mirror twin, i itself for parts centred on the axis, or None."""
    masks = [m.copy() for m in masks]
    n = len(masks)
    partner: List[Optional[int]] = [None] * n
    mirrored = [mirror(m, axis_x) for m in masks]

    # Best mutual matches first.
    cands = []
    for i in range(n):
        self_iou = iou(masks[i], mirrored[i])
        if self_iou >= SELF_MIN_IOU:
            cands.append((self_iou, i, i))
        for j in range(i + 1, n):
            s = iou(mirrored[i], masks[j])
            if s >= PAIR_MIN_IOU:
                cands.append((s, i, j))
    for _, i, j in sorted(cands, reverse=True):
        if partner[i] is not None or partner[j] is not None:
            continue
        partner[i], partner[j] = j, i
        if i == j:
            masks[i] = average_shape(masks[i], mirrored[i])
        else:
            avg = average_shape(masks[i], mirrored[j])
            masks[i], masks[j] = avg, mirror(avg, axis_x)

    if symmetry >= SPLIT_MIN_SYMMETRY:
        _split_by_mirror(masks, partner, axis_x, region)

    if symmetry >= SYNTH_MIN_SYMMETRY:
        taken = np.logical_or.reduce(masks) if masks else None
        for i in range(n):
            if partner[i] is not None:
                continue
            twin = mirror(masks[i], axis_x)
            if twin.sum() < 0.5 * masks[i].sum():  # mirrored off the image
                continue
            if region is not None and (twin & region).sum() < 0.7 * twin.sum():
                continue
            if (twin & taken & ~masks[i]).sum() > SYNTH_MAX_OVERLAP * twin.sum():
                continue
            masks.append(twin)
            partner.append(i)
            partner[i] = len(masks) - 1
            taken |= twin
    return masks, partner


PROP_MIN_TWIN_INSIDE = 0.25   # an unpaired part whose mirror image lies less than this far inside the silhouette is a prop


def drop_props(masks: List[np.ndarray], partner: List[Optional[int]], axis_x: float, region: np.ndarray
               ) -> Tuple[List[np.ndarray], List[Optional[int]]]:
    """Remove unpaired parts that cannot be part of the mandir: a lamp or vase beside it.

    In a symmetric mandir every part has a mirror position inside the silhouette. An unpaired part whose mirror image
    falls (almost) entirely outside it stands alone beside the mandir. Partner indices are renumbered to match."""
    keep = []
    for i, (m, p) in enumerate(zip(masks, partner)):
        if p is None and m.any():
            twin = mirror(m, axis_x)
            if (twin & region).sum() < PROP_MIN_TWIN_INSIDE * max(int(twin.sum()), 1):
                continue
        keep.append(i)
    if len(keep) == len(masks):
        return masks, partner
    new = {old: k for k, old in enumerate(keep)}
    return [masks[i] for i in keep], [new.get(partner[i]) if partner[i] is not None else None for i in keep]
