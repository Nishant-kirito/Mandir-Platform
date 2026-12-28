from itertools import combinations

from fastapi.testclient import TestClient
from shapely.geometry import box

from app.main import create_app
from app.pipeline.nesting import Piece, nest, too_small_for_tool

from .conftest import FakeSegmenter, encode, make_mandir_image


def _pieces(sizes):
    return [Piece(f"p{i}", "panel", box(0, 0, w, h)) for i, (w, h) in enumerate(sizes)]


def test_nest_packs_without_overlap_and_keeps_tool_spacing():
    sizes = [(900, 450), (900, 450), (450, 1150), (450, 1150), (850, 1150), (600, 300), (300, 300), (1000, 200)] * 2
    sheets, oversize = nest(_pieces(sizes), 2440, 1220, spacing=12, edge_margin=10, allow_rotation=True)
    assert not oversize
    assert sum(len(s.placements) for s in sheets) == len(sizes)
    assert len(sheets) <= 6  # 6.4 m² of parts on 2.98 m² sheets
    for s in sheets:
        placed = [p.placed(p.piece.outline) for p in s.placements]
        for poly in placed:
            minx, miny, maxx, maxy = poly.bounds
            assert minx >= 10 - 1e-6 and miny >= 10 - 1e-6 and maxx <= 2430 + 1e-6 and maxy <= 1210 + 1e-6
        for a, b in combinations(placed, 2):
            assert a.distance(b) >= 12 - 1e-6


def test_nest_rotates_long_parts_and_reports_oversize():
    tall = _pieces([(300, 2000)])
    sheets, oversize = nest(tall, 2440, 1220, 12, 10, allow_rotation=True)
    assert not oversize and sheets[0].placements[0].rotated
    _, oversize = nest(tall, 2440, 1220, 12, 10, allow_rotation=False)
    assert [p.name for p in oversize] == ["p0"]


def test_aperture_smaller_than_cutter_is_flagged():
    assert too_small_for_tool(box(0, 0, 4, 4), 6)
    assert not too_small_for_tool(box(0, 0, 20, 20), 6)


def test_nesting_endpoint_quotes_and_writes_machinable_dxf(settings):
    import ezdxf

    from .test_api import _finished_job

    with TestClient(create_app(settings, FakeSegmenter())) as client:
        job = _finished_job(client)
        jid = job["id"]
        model = client.get(f"/jobs/{jid}/model").json()
        shelves = [p for p in model["cut_pieces"] if p["label"] == "shelf"]
        assert shelves and all(p["height_mm"] == 0.6 * 450 for p in shelves)  # real board depth, not the front edge
        holes = sum(len(p["holes_mm"]) for p in model["cut_pieces"])
        assert holes == job["result"]["jaali_exported"] > 0

        resp = client.post(f"/jobs/{jid}/nesting", json={"sheet_price": 5000, "margin_pct": 20})
        assert resp.status_code == 200, resp.text
        res = resp.json()
        q = res["quote"]
        assert q["sheets"] == len(res["sheets"]) >= 1 and q["sheet_cost"] == 5000 * q["sheets"]
        assert abs(q["total"] - q["subtotal"] * 1.2) < 0.05
        assert q["passes"] == 5  # 25 mm board at 6 mm per pass
        assert res["checks"][0]["level"] == "ok"
        assert sum(len(s["pieces"]) for s in res["sheets"]) == len(model["cut_pieces"])

        dxf = client.get(res["artifact"]["url"])
        assert dxf.status_code == 200
        path = settings.output_dir / "jobs" / jid / "nested_sheets.dxf"
        msp = ezdxf.readfile(path).modelspace()
        assert msp.doc.units == ezdxf.units.MM
        cut = msp.query('LWPOLYLINE[layer=="CUT_LINES"]')
        assert len(cut) == len(model["cut_pieces"]) and all(e.closed for e in cut)
        assert len(msp.query('LWPOLYLINE[layer=="JAALI_VECTORS"]')) == holes
        assert len(msp.query('LWPOLYLINE[layer=="SHEET"]')) == q["sheets"]

        bad = client.post(f"/jobs/{jid}/nesting", json={"tool_diameter_mm": 8, "spacing_mm": 5})
        assert bad.status_code == 422


def test_materials_nest_separately_and_price_per_material(settings):
    from .test_api import _finished_job

    materials = [
        {"id": "teak25", "name": "Teak ply", "thickness_mm": 25, "sheet_price": 6500},
        {"id": "ply18", "name": "BWP ply", "thickness_mm": 18, "sheet_price": 3200},
        {"id": "mdf12", "name": "MDF", "thickness_mm": 12, "sheet_width_mm": 1830, "sheet_height_mm": 915, "sheet_price": 1500},
    ]
    with TestClient(create_app(settings, FakeSegmenter())) as client:
        jid = _finished_job(client)["id"]
        pieces = client.get(f"/jobs/{jid}/model").json()["cut_pieces"]
        drawer = next(p["name"] for p in pieces if p["label"] == "drawer_front")
        req = {
            "materials": materials,
            "assignments": {"carcass": "ply18", "jaali_insert": "mdf12", "drawer_front": "teak25"},
            "overrides": {drawer: "ply18"},
        }
        res = client.post(f"/jobs/{jid}/nesting", json=req).json()
        lines = {line["material_id"]: line for line in res["quote"]["materials"]}
        assert sum(line["pieces"] for line in lines.values()) == len(pieces)
        assert {k: lines[k]["passes"] for k in lines} == {k: v for k, v in {"teak25": 5, "ply18": 3, "mdf12": 2}.items() if k in lines}
        assert lines["mdf12"]["pieces"] == 1 and lines["ply18"]["pieces"] == 5 + 1  # carcass + overridden drawer
        assert abs(res["quote"]["sheet_cost"] - sum(line["cost"] for line in lines.values())) < 0.01
        mdf_sheets = [s for s in res["sheets"] if s["material_id"] == "mdf12"]
        assert mdf_sheets and all(s["width_mm"] == 1830 and s["thickness_mm"] == 12 for s in mdf_sheets)
        # Pieces never share a sheet across materials.
        for s in res["sheets"]:
            for p in s["pieces"]:
                expected = req["overrides"].get(p["name"]) or req["assignments"].get(p["label"], "teak25")
                assert expected == s["material_id"]

        bad = client.post(f"/jobs/{jid}/nesting", json={**req, "assignments": {"shelf": "nope"}})
        assert bad.status_code == 422


def test_motifs_are_trimmed_to_their_part():
    from app.pipeline.nesting import build_cut_pieces
    from app.pipeline.types import Part
    from app.schemas import MandirParameters

    panel = Part("panel_p1", "front_component", box(0, 0, 100, 100))
    spill = box(60, 40, 130, 60)  # centroid (95, 50) is inside the panel, but it runs 30 mm past the edge
    pieces, orphans = build_cut_pieces({"p1": panel}, {"p1": "panel"}, [], [], MandirParameters(), [spill])
    (piece,) = pieces
    assert orphans == 0 and len(piece.carving) == 1
    assert piece.outline.buffer(1e-6).contains(piece.carving[0])
    assert piece.carving[0].bounds[2] <= 100 + 1e-6
