"""Score saved jobs: render the design back onto the photo and report how closely they agree.

    python scripts/score_job.py output/jobs/<id> [more job dirs ...] [--write]

Prints the headline numbers per job; --write also saves score.json and score_overlay.jpg next to the job (green = design,
red outline = a traced part the design did not use, grey = a shape deliberately ignored)."""
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.design.hybrid import traced_design  # noqa: E402
from app.design.template import build_design  # noqa: E402
from app.eval.score import score  # noqa: E402
from app.pipeline.run import _photo, load_design, load_detection  # noqa: E402


def score_job(job: Path):
    record, detection, photo = load_design(job), load_detection(job), _photo(job)
    if record is None:
        raise SystemExit(f"{job}: no fitted design")
    frame = record.frame_px or tuple(detection.subject_bbox_px)
    params = record.params
    if "--fresh" in sys.argv:   # what a new upload would get today: the stored design predates later fit fixes
        from app.design.sync import reserve_crown_space
        from app.pipeline.calibration import PixelToMM
        params, _ = reserve_crown_space(params, detection.parts, PixelToMM(frame, params.width_mm, params.height_mm))
    design = traced_design(build_design(params), detection, photo, frame)
    return score(design, detection, frame, photo)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    write = "--write" in sys.argv
    for a in args:
        job = Path(a)
        try:
            report, overlay = score_job(job)
        except SystemExit as exc:
            print(exc)
            continue
        bands = "  ".join(f"{b.iou:.2f}/{b.detail_recall:.2f}" for b in report.bands)
        print(f"{job.name[:8]}  outline IoU {report.silhouette_iou:.2f}  detail recall {report.detail_recall:.2f} precision {report.detail_precision:.2f}  "
              f"parts used {report.part_recall:.2f} of {report.parts_total}  bands IoU/detail (top→bottom) {bands}")
        for line in report.summary:
            print("    -", line)
        if write:
            (job / "score.json").write_text(report.model_dump_json(indent=2))
            cv2.imwrite(str(job / "score_overlay.jpg"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
