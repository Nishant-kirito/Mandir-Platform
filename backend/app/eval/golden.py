"""Golden fixtures: frozen photo + traced parts + fitted design, rebuilt with the current code and measured.

The fixtures (tests/golden/<name>/) are real jobs. Rebuilding a design from them needs no models (the traced parts and the fitted
parameters are frozen), so the result depends only on the design code (template, hybrid, symmetry, sync, depths ...). That is
the part that regressed again and again by one photo's fix breaking another's, and what this guards. A change to the
*detection* models (SAM, CLIP ...) is not covered: re-trace and re-freeze for that."""
import json
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
from shapely.geometry import Point, box

from ..design.hybrid import traced_design
from ..design.motifs import place
from ..design.symmetry_audit import design_symmetry
from ..design.template import build_design
from ..schemas import DesignRecord, Detection, Motif
from .score import score

GOLDEN_DIR = Path(__file__).resolve().parents[2] / "tests" / "golden"
BASELINE = GOLDEN_DIR / "baseline.json"
OVERLAP_SHARE = 0.1


def names():
    return sorted(p.name for p in GOLDEN_DIR.iterdir() if (p / "design.json").exists()) if GOLDEN_DIR.exists() else []


def build(name: str):
    d = GOLDEN_DIR / name
    record = DesignRecord.model_validate_json((d / "design.json").read_text())       # raises if the saved design is invalid
    detection = Detection.model_validate_json((d / "detection.json").read_text())
    photo = cv2.cvtColor(cv2.imread(str(d / "source.jpg")), cv2.COLOR_BGR2RGB)
    frame = record.frame_px or tuple(detection.subject_bbox_px)
    design = traced_design(build_design(record.params), detection, photo, frame)
    return design, detection, record, photo, frame


def overlapping_pairs(shapes) -> int:
    return sum(1 for i, a in enumerate(shapes) for b in shapes[i + 1:]
               if a.intersects(b) and a.intersection(b).area > OVERLAP_SHARE * min(a.area, b.area))


def measure(name: str) -> Dict[str, object]:
    design, detection, record, photo, frame = build(name)
    report, _ = score(design, detection, frame, photo)
    cuts = [c for c in design.components if c.view == "front" and c.cut]
    audit = design_symmetry(design)
    back = next((c for c in design.components if c.key == "back"), None)
    om_pieces = None
    placed = next((q for q in (back.provenance if back is not None else []) if q.startswith("om:")), None)
    if placed is not None and record.params.back.motif == Motif.om:
        # The Om is whatever lies in its own box; compare it with one library Om placed there. Area is the measure that sees a
        # duplicate even when the overlap merge has fused the copies back into the same number of pieces.
        ox, oy, side = (float(v) for v in placed[3:].split(","))
        library = place(Motif.om, ox, oy, side, side)
        om_box = box(ox - 0.6 * side, oy - 0.6 * side, ox + 0.6 * side, oy + 0.6 * side)
        inside = [h for h in back.holes if h.within(om_box)]   # wholly inside: a ring round it is not part of the Om
        om_pieces = (len(inside), len(library), round(sum(h.area for h in inside) / max(sum(q.area for q in library), 1.0), 3))
    composed = [c.key for c in design.components if any(q.startswith("stamp:") for q in c.provenance) and c.key != "back"]
    ornate_unfilled = [z.board for z in design.zones if z.kind == "carved" and "no library pattern" in z.note]
    return {
        "outline": report.silhouette_iou, "detail": report.detail_recall, "parts_used": report.part_recall,
        "overlapping_cut_pairs": sum(overlapping_pairs(c.holes) + overlapping_pairs(c.carving) for c in cuts),
        "back_is_asymmetric_flagged": bool(back.asymmetric) if back is not None else None,
        "om_pieces_in_medallion": om_pieces,
        "symmetry": round(audit.score, 3), "unpaired": sorted(audit.unpaired),
        "composed_boards": len(composed), "ornate_unfilled": len(ornate_unfilled),
    }


def load_baseline() -> Dict[str, Dict[str, object]]:
    return json.loads(BASELINE.read_text()) if BASELINE.exists() else {}


def write_baseline() -> Dict[str, Dict[str, object]]:
    out = {n: measure(n) for n in names()}
    BASELINE.write_text(json.dumps(out, indent=2, sort_keys=True))
    return out
