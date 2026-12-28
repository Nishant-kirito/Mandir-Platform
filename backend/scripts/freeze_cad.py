"""Freeze a workshop CAD drawing (vector PDF) as tests/golden/<name>/cad.json.

    python scripts/freeze_cad.py drawing.pdf <name> --front 230 1440 --back 1620 2540 --width-in 54 --depth-in 24 --drawers 4

--front/--back are the y-ranges (PDF points, y down) of the two views; --width-in is the stated overall width. Needs PyMuPDF
(pip install pymupdf) only here, never in the tests."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.eval import cad  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("pdf"); a.add_argument("name")
    a.add_argument("--front", nargs=2, type=float, required=True); a.add_argument("--back", nargs=2, type=float)
    a.add_argument("--width-in", type=float, required=True); a.add_argument("--depth-in", type=float, default=0.0)
    a.add_argument("--drawers", type=int, default=0)
    args = a.parse_args()
    front = cad.extract(Path(args.pdf), tuple(args.front), args.width_in)
    out = {"front": {"boards": front["boards"]}, "width_in": args.width_in, "height_in": front["height_in"],
           "depth_in": args.depth_in, "drawers": args.drawers, "labels": {}}
    if args.back:
        out["back"] = {"boards": cad.extract(Path(args.pdf), tuple(args.back), args.width_in)["boards"]}
    dest = Path(__file__).resolve().parents[1] / "tests" / "golden" / args.name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "cad.json").write_text(json.dumps(out))
    print("wrote", dest / "cad.json", "- add the drawing's own dimension labels under 'labels' to check the reading")


if __name__ == "__main__":
    main()
