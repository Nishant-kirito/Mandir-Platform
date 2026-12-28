import time

import ezdxf
from fastapi.testclient import TestClient

from app.main import create_app
from app.pipeline.run import DXF_NAME, MACRO_NAME, PREVIEW_NAME, SHEET_DXF_NAME, SHEET_SVG_NAME

from .conftest import PARTS, FakeSegmenter, encode, make_mandir_image

FORM = {"width_mm": "900", "height_mm": "1200", "depth_mm": "450", "material_thickness": "25"}
STRUCTURAL = 5


def _wait(client, job_id, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def _submit(client, data, content_type="image/png", form=FORM):
    return client.post("/jobs", files={"file": ("../../evil name.png", data, content_type)}, data=form)


def _finished_job(client):
    resp = _submit(client, encode(make_mandir_image()))
    assert resp.status_code == 202
    job = _wait(client, resp.json()["id"])
    assert job["status"] == "succeeded", job
    return job


def _dxf(settings, job_id):
    return ezdxf.readfile(settings.output_dir / "jobs" / job_id / DXF_NAME).modelspace()


def test_job_produces_dxf_from_detected_parts(settings):
    with TestClient(create_app(settings, FakeSegmenter())) as client:
        job = _finished_job(client)
        result = job["result"]
        parts = result["detected_parts"]

        assert result["revision"] == 1
        assert len(parts) == 9 and all(p["cut"] for p in parts)
        jaali_part = next(p for p in parts if p["label"] == "jaali_insert")
        assert jaali_part["jaali_paths"] == result["jaali_exported"] > 0

        for a in result["artifacts"]:
            assert client.get(a["url"]).status_code == 200
        assert {a["name"] for a in result["artifacts"]} == {DXF_NAME, MACRO_NAME, PREVIEW_NAME, SHEET_SVG_NAME, SHEET_DXF_NAME}
        src = client.get(result["image"]["url"])
        assert src.status_code == 200 and src.headers["content-type"] == "image/jpeg"

        msp = _dxf(settings, job["id"])
        assert msp.doc.units == ezdxf.units.MM
        assert len(msp.query('LWPOLYLINE[layer=="CUT_LINES"]')) == len(parts) + STRUCTURAL
        assert len(msp.query('LWPOLYLINE[layer=="JAALI_VECTORS"]')) == result["jaali_exported"]
        # Coloured inlay on the back panel is exported for V-carving, never cut through.
        assert result["carving_exported"] > 0
        assert len(msp.query('LWPOLYLINE[layer=="CARVING"]')) == result["carving_exported"]
        for p in parts:  # everything lies inside the requested frame
            b = p["bbox_mm"]
            assert b["min_x"] >= 0 and b["min_y"] >= 0 and b["max_x"] <= 900 and b["max_y"] <= 1200

        assert not list(settings.output_dir.rglob("*evil*"))
        assert client.get(f"/jobs/{job['id']}/artifacts/detection.json").status_code == 404


def test_corrections_regenerate_files(settings):
    seg = FakeSegmenter(parts=[p for p in FakeSegmenter().parts if p != "shelf_right"])  # auto-detection misses a shelf
    with TestClient(create_app(settings, seg)) as client:
        job = _finished_job(client)
        parts = [{k: p[k] for k in ("id", "label", "source", "polygon_px")} for p in job["result"]["detected_parts"]]

        x0, y0, x1, y1 = PARTS["shelf_right"]
        added = client.post(f"/jobs/{job['id']}/parts/segment", json={"x": (x0 + x1) // 2, "y": (y0 + y1) // 2})
        assert added.status_code == 200
        added = added.json()
        assert added["label"] == "shelf" and added["source"] == "user"

        crown = next(p for p in parts if p["label"] == "crown")
        crown["label"] = "opening"  # user says: don't cut this
        drawers = [p for p in parts if p["label"] == "drawer_front"]
        edited = [p for p in parts if p is not drawers[0]] + [added]

        resp = client.put(f"/jobs/{job['id']}/parts", json={"parts": edited})
        assert resp.status_code == 200
        result = resp.json()["result"]
        assert result["revision"] == 2
        assert all(a["url"].endswith("?rev=2") for a in result["artifacts"])
        assert next(p for p in result["detected_parts"] if p["id"] == crown["id"])["cut"] is False

        cut_front = len(edited) - 1  # crown relabelled as opening
        assert len(_dxf(settings, job["id"]).query('LWPOLYLINE[layer=="CUT_LINES"]')) == cut_front + STRUCTURAL
        assert client.get(f"/jobs/{job['id']}").json()["result"]["revision"] == 2


def test_group_parts_and_change_shape(settings):
    with TestClient(create_app(settings, FakeSegmenter())) as client:
        job = _finished_job(client)
        jid = job["id"]
        parts = [{k: p[k] for k in ("id", "label", "source", "shape", "polygon_px")} for p in job["result"]["detected_parts"]]
        # Detection outlines are cleaned up: every board comes out as an exact rectangle.
        boards = [p for p in job["result"]["detected_parts"] if p["label"] in ("shelf", "pillar", "drawer_front")]
        assert boards and all(p["fitted_shape"] == "rectangle" and len(p["outline_px"]) == 4 for p in boards)

        # A pillar mis-detected as two pieces with a small gap is grouped back into one board (label of the larger piece).
        x0, y0, x1, y1 = PARTS["pillar_left"]
        top = {"id": "a", "label": "pillar", "polygon_px": [[x0, y0], [x1, y0], [x1, 300], [x0, 300]]}
        bottom = {"id": "b", "label": "shelf", "polygon_px": [[x0, 308], [x1, 308], [x1, y1], [x0, y1]]}
        merged = client.post(f"/jobs/{jid}/parts/merge", json={"parts": [top, bottom]})
        assert merged.status_code == 200, merged.text
        merged = merged.json()
        assert merged["label"] == "pillar" and merged["fitted_shape"] == "rectangle"
        xs = [x for x, _ in merged["outline_px"]]
        ys = [y for _, y in merged["outline_px"]]
        assert (min(xs), min(ys), max(xs), max(ys)) == (x0, y0, x1, y1)
        assert client.post(f"/jobs/{jid}/parts/merge", json={"parts": [top]}).status_code == 422
        # The group remembers its pieces, so it can be ungrouped exactly.
        assert [m["id"] for m in merged["members"]] == ["a", "b"]
        assert merged["members"][1]["polygon_px"] == bottom["polygon_px"]

        # Any part can be cut in two along a drawn line; a stroke stopping short of the edges still cuts through.
        whole = {"id": "w", "label": "pillar", "polygon_px": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}
        pieces = client.post(f"/jobs/{jid}/parts/split", json={"part": whole, "line_px": [[x0 + 3, 250], [x1 - 3, 250]]})
        assert pieces.status_code == 200, pieces.text
        pieces = pieces.json()
        assert len(pieces) == 2 and all(p["label"] == "pillar" and p["fitted_shape"] == "rectangle" for p in pieces)
        spans = sorted((min(y for _, y in p["outline_px"]), max(y for _, y in p["outline_px"])) for p in pieces)
        assert spans == [(y0, 250), (250, y1)]
        miss = client.post(f"/jobs/{jid}/parts/split", json={"part": whole, "line_px": [[0, 5], [10, 5]]})
        assert miss.status_code == 422

        drawer = next(p for p in parts if p["label"] == "drawer_front")
        freeform = client.post(f"/jobs/{jid}/parts/outline", json={"part": {**drawer, "shape": "ellipse"}}).json()
        assert freeform["fitted_shape"] == "ellipse" and len(freeform["outline_px"]) > 40

        # Saved shape overrides are honoured in the regenerated DXF.
        drawer["shape"] = "ellipse"
        saved = client.put(f"/jobs/{jid}/parts", json={"parts": parts}).json()["result"]
        assert next(p for p in saved["detected_parts"] if p["id"] == drawer["id"])["fitted_shape"] == "ellipse"
        cut = _dxf(settings, jid).query('LWPOLYLINE[layer=="CUT_LINES"]')
        assert sorted(len(e) for e in cut)[-1] > 40 and sum(len(e) == 4 for e in cut) >= len(parts) - 2


def test_hand_adjusted_outline_is_kept_exactly(settings):
    with TestClient(create_app(settings, FakeSegmenter())) as client:
        job = _finished_job(client)
        jid = job["id"]
        parts = [{k: p[k] for k in ("id", "label", "source", "shape", "polygon_px")} for p in job["result"]["detected_parts"]]
        shelf = next(p for p in parts if p["label"] == "shelf")
        # User drags the shelf's right edge to 2 px short of the back panel: auto-snapping would otherwise move it.
        x0, y0, _, y1 = PARTS["shelf_left"]
        shelf["polygon_px"] = [[x0, y0], [x0 + 63, y0], [x0 + 63, y1], [x0, y1]]
        shelf["shape"] = "custom"
        result = client.put(f"/jobs/{jid}/parts", json={"parts": parts}).json()["result"]
        saved = next(p for p in result["detected_parts"] if p["id"] == shelf["id"])
        assert saved["fitted_shape"] == "rectangle"
        assert sorted(map(tuple, saved["outline_px"])) == sorted(map(tuple, shelf["polygon_px"]))

        model = client.get(f"/jobs/{jid}/model").json()
        assert model["revision"] == 2
        assert len(model["front_parts"]) == len(parts) and len(model["structural_parts"]) == STRUCTURAL
        assert len(model["jaali_mm"]) == result["jaali_exported"]
        assert client.get("/jobs/nope/model").status_code == 404


def test_correction_validation(settings):
    with TestClient(create_app(settings, FakeSegmenter())) as client:
        job = _finished_job(client)
        jid = job["id"]
        base = {"id": "a", "label": "shelf", "polygon_px": [[0, 0], [10, 0], [10, 10]]}
        assert client.put(f"/jobs/{jid}/parts", json={"parts": [{**base, "label": "roof"}]}).status_code == 422
        assert client.put(f"/jobs/{jid}/parts", json={"parts": [base, base]}).status_code == 422
        assert client.put(f"/jobs/{jid}/parts", json={"parts": [{**base, "polygon_px": [[0, 0]]}]}).status_code == 422
        assert client.post(f"/jobs/{jid}/parts/segment", json={"x": 5000, "y": 1}).status_code == 422
        assert client.post(f"/jobs/{jid}/parts/segment", json={"x": 5, "y": 5}).status_code == 422  # nothing there
        assert client.put("/jobs/nope/parts", json={"parts": [base]}).status_code == 404


def test_rejects_bad_inputs(settings):
    with TestClient(create_app(settings, FakeSegmenter())) as client:
        assert _submit(client, b"not an image").status_code == 415
        assert _submit(client, encode(make_mandir_image()), content_type="application/pdf").status_code == 415
        assert _submit(client, b"\0" * (settings.max_upload_bytes + 1)).status_code == 413
        bad = _submit(client, encode(make_mandir_image()), form={**FORM, "material_thickness": "800"})
        assert bad.status_code == 422 and "thickness" in bad.json()["detail"]


def test_cors_only_allows_configured_origins(settings):
    with TestClient(create_app(settings, FakeSegmenter())) as client:
        ok = client.get("/health", headers={"Origin": "http://localhost:3000"})
        bad = client.get("/health", headers={"Origin": "https://evil.example"})
        assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
        assert "access-control-allow-origin" not in bad.headers
        assert ok.headers.get("x-request-id")


def test_segmentation_failure_marks_job_failed(settings):
    class Boom(FakeSegmenter):
        def auto_segment(self, *a, **k):
            raise RuntimeError("model crashed")

    with TestClient(create_app(settings, Boom())) as client:
        job = _wait(client, _submit(client, encode(make_mandir_image())).json()["id"])
        assert job["status"] == "failed" and "model crashed" in job["error"]
