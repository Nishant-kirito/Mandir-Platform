"""Freeze a saved job as a golden fixture: its photo, traced parts and fitted design.

    python scripts/make_golden.py <job_dir> <name> [--record path/to/design.json] [--crown-space]

--record uses that DesignRecord instead of the job's own (for a job whose stored fit predates a fix); --crown-space applies the
crown-space reservation the fit now does. The fixture goes to tests/golden/<name>/. Run scripts/update_golden_baseline.py after."""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.design.sync import reserve_crown_space  # noqa: E402
from app.pipeline.calibration import PixelToMM  # noqa: E402
from app.pipeline.run import load_design, load_detection  # noqa: E402
from app.schemas import DesignRecord  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    job, name = Path(args[0]), args[1]
    out = Path(__file__).resolve().parents[1] / "tests" / "golden" / name
    out.mkdir(parents=True, exist_ok=True)
    record = DesignRecord.model_validate_json(Path(sys.argv[sys.argv.index("--record") + 1]).read_text()) if "--record" in sys.argv else load_design(job)
    detection = load_detection(job)
    if "--crown-space" in sys.argv:
        frame = record.frame_px or tuple(detection.subject_bbox_px)
        p = record.params
        params, _ = reserve_crown_space(p, detection.parts, PixelToMM(tuple(frame), p.width_mm, p.height_mm))
        record = record.model_copy(update={"params": params})
    shutil.copy(job / "source.jpg", out / "source.jpg")
    (out / "detection.json").write_text(detection.model_dump_json())
    (out / "design.json").write_text(record.model_dump_json())
    print("wrote", out)


if __name__ == "__main__":
    main()
