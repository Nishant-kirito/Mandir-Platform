"""Build <library>/stamps.json from the SVG/DXF packs under <library>/incoming/.

    python scripts/build_stamps.py [--library DIR]

Each sub-folder of incoming/ is one pack; its README (if any) is scanned for the licence line. Stroke-only SVGs (line-art
concepts) are kept as quality "concept" with their outline only: not cut-ready. Run with the mandir env's python."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.design import stamps  # noqa: E402
from app.design.library import library_dir  # noqa: E402

KIND_BY_PACK = {"flower": "flower", "leaf": "leaf", "lotus": "lotus", "mandala": "mandala", "wreath": "wreath", "vine": "vine",
                "crowns": "crown", "loose": "artwork", "rar": "artwork"}
FREE = "free to use (confirmed by the workshop)"
LICENCE_BY_PACK = {"crowns": "original concept files (workshop-supplied)", "loose": FREE, "rar": FREE}


def licence_of(pack: Path) -> str:
    if pack.name in LICENCE_BY_PACK:
        return LICENCE_BY_PACK[pack.name]
    for readme in pack.glob("*.txt"):
        m = re.search(r"^(Free for[^\n]*)", readme.read_text(errors="ignore"), re.M)
        if m:
            return FREE + "; " + m.group(1).strip()
    return "unknown"


def add_panel(lib: Path, id_: str, source: str, material) -> None:
    """Append (replace) a panel in the existing library index: material at unit height, cut-outs are its interiors."""
    index = lib / "index.json"
    entries = [e for e in json.loads(index.read_text()) if e["id"] != id_] if index.exists() else []
    shape = stamps.normalise(material, y_down=False)
    x0, _, x1, _ = shape.bounds
    entries.append({"id": id_, "role": "jaali_strip" if (x1 - x0) < 0.6 else "back_panel", "source": source, "quality": "vector",
                    "aspect": round(x1 - x0, 4), "deity": False, "symmetry": round(stamps.symmetry_of(shape), 3),
                    "wkt": shape.simplify(0.0003).wkt})
    index.write_text(json.dumps(entries))
    print("added panel", id_, "aspect", round(x1 - x0, 3), "cut-outs", len(list(stamps.polygons(shape.envelope.difference(shape)))))


def title_of(f: Path) -> str:
    m = re.search(r"<title>([^<]*)</title>", f.read_text(errors="ignore")[:2000])
    return (m.group(1).replace(" SVG", "").strip() if m else f.stem)


def main():
    lib = Path(sys.argv[sys.argv.index("--library") + 1]) if "--library" in sys.argv else library_dir()
    out, skipped = [], []
    for pack in sorted(p for p in (lib / "incoming").iterdir() if p.is_dir()):
        if pack.name == "crowns":   # line-art concepts (README): not cut-ready, and they carry no filled geometry to stamp
            skipped.append((pack.name, "line-art concepts kept as reference only"))
            continue
        kind, licence = KIND_BY_PACK.get(pack.name, "artwork"), licence_of(pack)
        for f in sorted(list(pack.glob("*.svg")) + list(pack.glob("*.dxf"))):
            try:
                if f.suffix == ".svg":
                    geom = stamps.parse_svg(f)
                    quality = "traced" if pack.name == "loose" else "concept" if pack.name == "crowns" else "vector"   # the crown pack is line-art concepts (README)
                    y_down = True
                    if geom is None:   # line art: keep the stroked outline as a concept reference only
                        skipped.append((f.name, "stroke-only"))
                        continue
                else:
                    geom = stamps.parse_dxf(f)   # a jaali/back panel: goes to the panel library (index.json), not the stamps
                    if geom is None:
                        skipped.append((f.name, "no closed outlines"))
                        continue
                    add_panel(lib, f"{pack.name}/{f.stem}", f"{pack.name}/{f.name}", geom)
                    continue
                s = stamps.make(f"{pack.name}/{f.stem}", kind, title_of(f) if f.suffix == ".svg" else f.stem, f"{pack.name}/{f.name}",
                                licence, quality, geom, y_down)
                if s is None:
                    skipped.append((f.name, "empty"))
                    continue
                out.append({"id": s.id, "kind": s.kind, "name": s.name, "source": s.source, "licence": s.licence,
                            "quality": s.quality, "aspect": round(s.aspect, 4), "min_width_ratio": round(s.min_width_ratio, 5),
                            "symmetry": round(s.symmetry, 3), "wkt": s.shape.simplify(0.0005).wkt})
            except Exception as e:  # noqa: BLE001
                skipped.append((f.name, f"{type(e).__name__}: {e}"))
    (lib / "stamps.json").write_text(json.dumps(out))
    kinds = {}
    for r in out:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"{len(out)} stamps {kinds}; skipped {len(skipped)}")
    for name, why in skipped[:20]:
        print("  skipped", name, why)


if __name__ == "__main__":
    main()
