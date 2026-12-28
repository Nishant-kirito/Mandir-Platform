"""Re-measure every golden fixture and write tests/golden/baseline.json.

Run this only when a change is meant to move the numbers (and look at the diff first). The golden test fails whenever a measure
drops below this baseline by more than its tolerance, so an unintended regression cannot hide in a baseline update by accident."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.eval.golden import BASELINE, load_baseline, write_baseline  # noqa: E402

before = load_baseline()
after = write_baseline()
for name, now in after.items():
    old = before.get(name, {})
    moves = {k: (old.get(k), v) for k, v in now.items() if isinstance(v, float) and old.get(k) != v}
    print(f"{name}: " + (", ".join(f"{k} {a}→{b}" for k, (a, b) in moves.items()) or ("unchanged" if old else "new")))
print("wrote", BASELINE)
