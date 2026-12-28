"""Score a design against a workshop CAD drawing (see cad.py): silhouette overlap, body proportions, board counts.

Both are brought to the drawing's own inches (our width and height stretched to the drawing's), so a job entered at a
different overall size is judged on proportion, not on the size someone typed in."""
from pathlib import Path
from typing import Dict

from shapely import affinity
from shapely.ops import unary_union

from . import cad as cadmod

# Behind the front frame (the drawing shows them only in its back view) or not boards at all.
SKIP_ROLES = frozenset({"reference", "back", "bay", "shelf", "mullion"})


def design_silhouette(design, width_in: float, height_in: float, everything: bool = True):
    """The design's front frame (reference-only pillars and add-ons too: the drawing shows them) in drawing inches."""
    p = design.params
    parts = [c.outline for c in design.components if c.view == "front" and c.role not in SKIP_ROLES and (everything or c.cut)]
    return affinity.scale(unary_union([q.buffer(0.5) for q in parts]), width_in / p.width_mm, height_in / p.height_mm, origin=(0, 0))


def score_against_cad(design, cad: Dict[str, object]) -> Dict[str, float]:
    W, H = float(cad["width_in"]), float(cad["height_in"])
    ref = cadmod.silhouette(cad["front"])
    ours = design_silhouette(design, W, H)
    union = ref.union(ours).area
    mine, theirs = cadmod.landmarks(ours, W, H), cadmod.landmarks(ref, W, H)
    drawers = [c for c in design.components if c.view == "front" and c.role == "drawer"]
    return {
        "silhouette_iou": round(ref.intersection(ours).area / union, 3) if union else 0.0,
        "profile_error": round(cadmod.profile_error(ref, ours, W, H), 3),
        "cabinet_top": (round(mine["cabinet_top"], 3), round(theirs["cabinet_top"], 3)),
        "crown_height": (round(mine["crown_height"], 3), round(theirs["crown_height"], 3)),
        "drawers": (len(drawers), int(cad.get("drawers", 0))),
    }
