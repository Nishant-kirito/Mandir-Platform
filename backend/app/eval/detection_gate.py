"""Detection regression check: run the real models on the golden photos and compare the parse-quality self-check.

Slow (SAM + CLIP + depth, a few minutes on a GPU) and needs the models, so it is opt-in: `MANDIR_SLOW_TESTS=1 pytest -m slow`.
It covers what the frozen golden designs cannot: a change to segmentation, merging, labelling or the wall / prop filters."""
import json
from pathlib import Path
from typing import Dict

import cv2

from ..core.config import Settings
from ..core.device import default_sam_model
from ..pipeline.background import SaliencyForeground
from ..pipeline.run import detect
from ..pipeline.scene import OnnxDepth
from ..pipeline.segmentation import SamSegmenter
from ..pipeline.selfcheck import assess
from ..design.recognize import ClipRecognizer
from .golden import GOLDEN_DIR, names

BASELINE = GOLDEN_DIR / "detection_baseline.json"


def measure_all() -> Dict[str, Dict[str, float]]:
    s = Settings()
    seg = SamSegmenter(default_sam_model(), tuple(s.sam_grid), min_iou_score=s.sam_min_iou_score)
    fg, dep, rec = SaliencyForeground(s.model_dir), OnnxDepth(s.model_dir), ClipRecognizer(s.clip_model_id)
    out = {}
    for name in names():
        img = cv2.cvtColor(cv2.imread(str(GOLDEN_DIR / name / "source.jpg")), cv2.COLOR_BGR2RGB)
        det = detect(img, seg, name, foreground=fg, depth=dep.relative_depth(img), recognizer=rec)
        q = assess(det)
        out[name] = {"parts": len(det.parts), "coverage": round(q.coverage, 3), "generic": round(q.generic, 3), "symmetry": round(q.symmetry, 3),
                     "ignored": len(det.ignored)}
    return out


def write_baseline() -> Dict[str, Dict[str, float]]:
    out = measure_all()
    BASELINE.write_text(json.dumps(out, indent=2, sort_keys=True))
    return out


def load_baseline() -> Dict[str, Dict[str, float]]:
    return json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
