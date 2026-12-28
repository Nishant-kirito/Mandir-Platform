"""Opt-in: run the real detection models on the golden photos. `MANDIR_SLOW_TESTS=1 python -m pytest -m slow`.

Fails when coverage or symmetry of the parse drops, or the share of unlabelled panels or of ignored shapes rises, past a
tolerance. It would have caught the wall-arch filter throwing away a real valance and canopy frame."""
import os

import pytest

from app.eval import detection_gate

pytestmark = [pytest.mark.slow, pytest.mark.skipif(os.environ.get("MANDIR_SLOW_TESTS") != "1", reason="set MANDIR_SLOW_TESTS=1 (needs the models)")]


def test_detection_has_not_regressed_on_the_golden_photos():
    base = detection_gate.load_baseline()
    assert base, "run scripts/update_detection_baseline.py first"
    now = detection_gate.measure_all()
    problems = []
    for name, b in base.items():
        n = now[name]
        if n["coverage"] < b["coverage"] - 0.04:
            problems.append(f"{name}: coverage {b['coverage']} → {n['coverage']}")
        if n["symmetry"] < b["symmetry"] - 0.04:
            problems.append(f"{name}: symmetry {b['symmetry']} → {n['symmetry']}")
        if n["generic"] > b["generic"] + 0.08:
            problems.append(f"{name}: unlabelled panels {b['generic']} → {n['generic']}")
        if n["ignored"] > b["ignored"] + 2:
            problems.append(f"{name}: {n['ignored']} shapes ignored (was {b['ignored']}): check the wall / prop / relief filters")
    assert not problems, "; ".join(problems)
