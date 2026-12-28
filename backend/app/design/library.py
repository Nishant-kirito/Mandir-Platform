"""The design library: clean vector designs from the workshop's own catalogue, retrieved to replace what the photo only
hints at.

A 1000 px photo cannot show a jaali or a mandala accurately, but it shows *which* one it is. For a back panel the photo's
lit pattern is compared with every library panel's cut-outs (both stretched to the board, softly, so small shifts do not
matter); when one matches well enough its exact vectors are placed on the board in place of the traced speckle.

The index is built by scripts/build_library.py into <library>/index.json. The library directory is taken from the
MANDIR_LIBRARY_DIR environment variable (default: design-library/ at the repo root, else ~/mandir-design-library). Without an index every function here is a
no-op and the design falls back to the traced pockets."""
import json
import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely import affinity, wkt
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from .motifs import polygons

log = logging.getLogger(__name__)

RES = 64                     # comparison raster, square (both sides are stretched to the board)
BLUR_SIGMA = 1.6             # px at RES: forgives small shifts and line-width differences
MATCH_MIN = 0.7              # soft-IoU a library panel needs to replace the traced pattern on its own (real photos score ~0.4: never auto-replaced)
MAX_ASPECT_RATIO = 1.35      # library panel vs board aspect: a panel stretched more than this is not the same design
FIT_MARGIN_FRACTION = 0.0    # library panels carry their own border
BACK_ROLES = frozenset({"back_panel"})


@dataclass
class Entry:
    id: str
    role: str                 # back_panel | jaali_strip | arch | ornament | mandir
    source: str
    quality: str              # vector | traced-lowres
    aspect: float             # width / height
    deity: bool
    material: Polygon         # unit height (y up, x in [0, aspect]); cut-outs are its interiors
    symmetry: float = 0.0
    raster: Optional[np.ndarray] = field(default=None, repr=False)


REPO_LIBRARY = Path(__file__).resolve().parents[3] / "design-library"


def library_dir() -> Path:
    if "MANDIR_LIBRARY_DIR" in os.environ:
        return Path(os.environ["MANDIR_LIBRARY_DIR"])
    return REPO_LIBRARY if REPO_LIBRARY.exists() else Path.home() / "mandir-design-library"


def mask_of(shapes: Sequence[Polygon], bounds: Tuple[float, float, float, float], n: int = RES, flip_y: bool = True) -> np.ndarray:
    """Binary raster of the union of `shapes` over `bounds`, stretched to n x n. Interiors stay empty."""
    x0, y0, x1, y1 = bounds
    sx, sy = (n - 1) / max(x1 - x0, 1e-9), (n - 1) / max(y1 - y0, 1e-9)
    img = np.zeros((n, n), np.uint8)

    def ring(r):
        pts = np.array([((x - x0) * sx, ((y1 - y) if flip_y else (y - y0)) * sy) for x, y in r.coords])
        return np.round(pts).astype(np.int32)

    for g in shapes:
        for p in polygons(g):
            cv2.fillPoly(img, [ring(p.exterior)], 1)
            for h in p.interiors:
                cv2.fillPoly(img, [ring(h)], 0)
    return img.astype(np.float32)


def soft(mask: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(mask, (0, 0), BLUR_SIGMA)


def soft_iou(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.maximum(a, b).sum()
    return float(np.minimum(a, b).sum() / denom) if denom > 0 else 0.0


def symmetrised(mask: np.ndarray) -> np.ndarray:
    """Mirror the half with more ink onto the other (the design is symmetric, the photo only roughly so)."""
    h = mask.shape[1] // 2
    left, right = mask[:, :h], mask[:, -h:]
    src = left if left.sum() >= right[:, ::-1].sum() else right[:, ::-1]
    out = mask.copy()
    out[:, :h] = src
    out[:, -h:] = src[:, ::-1]
    return out


def cutouts(entry: Entry) -> List[Polygon]:
    """The through-cuts of a library panel: its bounding box minus the material."""
    x0, y0, x1, y1 = entry.material.bounds
    return polygons(box(x0, y0, x1, y1).difference(entry.material))


def _rasters(entries: List[Entry]) -> None:
    for e in list(entries):
        try:
            x0, y0, x1, y1 = e.material.bounds
            e.raster = soft(mask_of(cutouts(e), (x0, y0, x1, y1)))
        except Exception:  # noqa: BLE001
            log.warning("library entry %s has unusable geometry; dropped", e.id)
            entries.remove(e)


@lru_cache(maxsize=2)
def load(path: Optional[str] = None) -> Tuple[Entry, ...]:
    index = Path(path) if path else library_dir() / "index.json"
    if not index.exists():
        return ()
    entries = []
    for rec in json.loads(index.read_text()):
        try:
            material = wkt.loads(rec["wkt"]).buffer(0)
            entries.append(Entry(rec["id"], rec["role"], rec["source"], rec["quality"], rec["aspect"], rec.get("deity", False),
                                 material, rec.get("symmetry", 0.0)))
        except Exception:  # noqa: BLE001
            log.warning("skipping malformed library entry %s", rec.get("id"))
    _rasters(entries)
    return tuple(entries)


@dataclass
class Match:
    entry: Entry
    score: float
    runner_up: float


def match_back_panel(board_bounds: Tuple[float, float, float, float], lit: Sequence[Polygon],
                     entries: Optional[Sequence[Entry]] = None) -> Optional[Match]:
    """Best library back panel for the pattern read from the photo, or None if nothing is good enough."""
    entries = load() if entries is None else entries
    candidates = [e for e in entries if e.role in BACK_ROLES and not e.deity and e.quality == "vector"]
    if not candidates or not lit:
        return None
    bx0, by0, bx1, by1 = board_bounds
    aspect = (bx1 - bx0) / max(by1 - by0, 1e-9)
    query = soft(symmetrised(mask_of(lit, board_bounds)))
    scored = []
    for e in candidates:
        ratio = max(aspect, e.aspect) / max(min(aspect, e.aspect), 1e-9)
        if ratio > MAX_ASPECT_RATIO:
            continue
        scored.append((soft_iou(query, e.raster), e))
    if not scored:
        return None
    scored.sort(key=lambda t: -t[0])
    best = scored[0]
    return Match(best[1], best[0], scored[1][0] if len(scored) > 1 else 0.0) if best[0] >= MATCH_MIN else None


def get(entry_id: str) -> Optional[Entry]:
    return next((e for e in load() if e.id == entry_id), None)


CONTAIN_MARGIN = 0.03      # of the board: clear border left around a panel that does not match the board's aspect
STRETCH_MAX_RATIO = 1.15   # aspects closer than this are stretched to fill; further apart the panel keeps its proportions


def place(entry: Entry, board_bounds: Tuple[float, float, float, float], clip: Optional[Polygon] = None) -> List[Polygon]:
    """The library panel's cut-outs placed on the board (mm): stretched to fill when the aspects nearly agree, else scaled
    uniformly to fit and centred, so an Om is never squashed."""
    x0, y0, x1, y1 = entry.material.bounds
    bx0, by0, bx1, by1 = board_bounds
    bw, bh = bx1 - bx0, by1 - by0
    ratio = max(bw / bh, entry.aspect) / min(bw / bh, entry.aspect)
    if ratio > STRETCH_MAX_RATIO:
        k = min(bw * (1 - 2 * CONTAIN_MARGIN) / (x1 - x0), bh * (1 - 2 * CONTAIN_MARGIN) / (y1 - y0))
        sx = sy = k
        bx0 += (bw - k * (x1 - x0)) / 2
        by0 += (bh - k * (y1 - y0)) / 2
    else:
        sx, sy = bw / (x1 - x0), bh / (y1 - y0)
    out = []
    for p in cutouts(entry):
        q = affinity.translate(affinity.scale(affinity.translate(p, -x0, -y0), sx, sy, origin=(0, 0)), bx0, by0)
        q = q if clip is None else q.intersection(clip)
        out += [s for s in polygons(q) if s.area > 1.0]
    return out


def catalogue(role: str = "back_panel", aspect: Optional[float] = None, limit: int = 60,
              entries: Optional[Sequence[Entry]] = None) -> List[Entry]:
    """Selectable library designs of a role (no deities, vector quality), the nearest in proportion to `aspect` first, then the
    most symmetric."""
    entries = load() if entries is None else entries
    found = [e for e in entries if e.role == role and not e.deity and e.quality == "vector"]

    def key(e: Entry):
        ratio = max(aspect, e.aspect) / min(aspect, e.aspect) if aspect else 1.0
        return (round(ratio, 2), -e.symmetry)

    return sorted(found, key=key)[:limit]


def thumbnail_svg(entry: Entry, size: int = 160) -> str:
    """The panel as a small SVG: material dark, cut-outs transparent."""
    x0, y0, x1, y1 = entry.material.bounds
    w, h = x1 - x0, y1 - y0

    def ring(r):
        return "M" + " L".join(f"{x - x0:.4f},{y1 - y:.4f}" for x, y in r.coords) + "Z"

    d = "".join(ring(p.exterior) + "".join(ring(i) for i in p.interiors) for p in polygons(entry.material))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.4f} {h:.4f}" width="{size * w / h:.0f}" height="{size}">'
            f'<path d="{d}" fill="#3b2a20" fill-rule="evenodd"/></svg>')
