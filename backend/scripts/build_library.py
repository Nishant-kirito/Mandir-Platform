"""Build <library>/index.json from the extracted PDF cells (processed_pdf/<source>/<cell>.json).

Each cell becomes an entry: role (back_panel, jaali_strip, border, arch, ornament, mandir), normalised geometry (unit
height, y up), aspect, mirror symmetry, and a deity flag (CLIP) so figures can be left out, as the workshop skips deities.

    python scripts/build_library.py [library_dir]
"""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from shapely import affinity, wkt
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import Settings  # noqa: E402
from app.design.library import library_dir, mask_of  # noqa: E402
from app.design.recognize import ClipRecognizer  # noqa: E402

DEITY_PROMPTS = {
    "deity": "a black silhouette of a Hindu god or goddess figure, a statue or a person",
    "pattern": "a decorative laser-cut jaali pattern or abstract ornament",
    "medallion": "a round mandala or flower medallion",
}
DEITY_MIN = 0.5
MIN_FILL = 0.35          # a panel: its material fills at least this share of its bounding box
MIN_PANEL_ASPECT, MAX_PANEL_ASPECT = 0.45, 1.7
STRIP_ASPECT = 0.45


def normalise(geom):
    x0, y0, x1, y1 = geom.bounds
    h = y1 - y0
    g = affinity.translate(geom, -x0, -y1)                      # top-left origin, y down
    return affinity.scale(g, 1 / h, -1 / h, origin=(0, 0))      # unit height, y up


def symmetry(geom) -> float:
    x0, _, x1, _ = geom.bounds
    m = affinity.scale(geom, -1, 1, origin=((x0 + x1) / 2, 0))
    union = geom.union(m).area
    return round(geom.intersection(m).area / union, 3) if union else 0.0


def role_of(source, rec, geom, quality, n_shapes):
    x0, y0, x1, y1 = geom.bounds
    aspect = (x1 - x0) / (y1 - y0)
    fill = geom.area / ((x1 - x0) * (y1 - y0))
    if quality == "traced-lowres":
        return "ornament"
    if source == "myrap":
        return "arch"
    if n_shapes > 3 or fill < MIN_FILL:
        return "mandir" if n_shapes > 3 else "ornament"
    if aspect < STRIP_ASPECT:
        return "jaali_strip"
    if aspect > MAX_PANEL_ASPECT:
        return "border"
    return "back_panel"


def thumb(geom, size=224):
    x0, y0, x1, y1 = geom.bounds
    m = mask_of([geom], (x0, y0, x1, y1), n=size)
    return cv2.cvtColor(((1 - m) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)


def main():
    lib = Path(sys.argv[1]) if len(sys.argv) > 1 else library_dir()
    rec_ = ClipRecognizer(Settings().clip_model_id)
    out, roles = [], Counter()
    for f in sorted((lib / "processed_pdf").glob("*/*.json")):
        rec = json.loads(f.read_text())
        shapes = [wkt.loads(s["wkt"]) for s in rec["shapes"]]
        if not shapes:
            continue
        if len(shapes) > 3:
            geom = unary_union(shapes)
        else:
            geom = max(shapes, key=lambda s: s.area)
        if geom.is_empty or geom.area <= 0:
            continue
        quality = rec.get("quality", "vector")
        role = role_of(rec["source"], rec, geom, quality, len(shapes))
        g = normalise(geom)
        x0, y0, x1, y1 = g.bounds
        entry = dict(id=f"{rec['source'].replace(' ', '_')}:{rec['cell']}", role=role, source=rec["source"], quality=quality,
                     aspect=round((x1 - x0) / (y1 - y0), 4), symmetry=symmetry(g), wkt=g.simplify(0.0005).wkt)
        if role in ("back_panel", "ornament", "jaali_strip"):
            scores = rec_.classify(thumb(g), DEITY_PROMPTS)
            entry["deity"] = scores.get("deity", 0) >= DEITY_MIN
        else:
            entry["deity"] = bool(rec.get("has_photo"))
        out.append(entry)
        roles[(role, "deity" if entry["deity"] else "ok")] += 1
    (lib / "index.json").write_text(json.dumps(out))
    print(len(out), "entries ->", lib / "index.json")
    for k, v in sorted(roles.items()):
        print("  ", k, v)


if __name__ == "__main__":
    main()
