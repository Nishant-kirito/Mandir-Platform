"""Run the real detection on the golden photos and record the parse-quality numbers (slow: needs the models)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.eval.detection_gate import BASELINE, write_baseline  # noqa: E402

for name, m in write_baseline().items():
    print(name, m)
print("wrote", BASELINE)
