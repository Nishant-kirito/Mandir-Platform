"""Print part-detection quality metrics for every stored job (no models needed).

    python scripts/evaluate_jobs.py [output/jobs]

Run it before and after a pipeline change to see whether parts became more complete, more symmetric and better labelled.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.evaluate import evaluate_detection  # noqa: E402
from app.schemas import Detection  # noqa: E402

COLUMNS = ("parts", "coverage", "overlap", "panel_share", "mirror_iou", "pair_score", "largest_share")


def axis_of(job: Path):
    try:
        evidence = json.loads((job / "design.json").read_text())["evidence"]
        for e in evidence:
            if e["name"] == "symmetry axis":
                return float(e["value"].split("=")[1].split()[0])
    except Exception:
        pass
    return None


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "output" / "jobs"
    print(f"{'job':10}" + "".join(f"{c:>14}" for c in COLUMNS))
    sums = {c: 0.0 for c in COLUMNS}
    n = 0
    for job in sorted(root.iterdir()):
        f = job / "detection.json"
        if not f.exists():
            continue
        m = evaluate_detection(Detection.model_validate_json(f.read_text()), axis_of(job))
        print(f"{job.name[:8]:10}" + "".join(f"{m[c]:>14}" for c in COLUMNS))
        for c in COLUMNS:
            sums[c] += float(m[c])
        n += 1
    if n:
        print(f"{'mean':10}" + "".join(f"{sums[c] / n:>14.3f}" for c in COLUMNS))


if __name__ == "__main__":
    main()
