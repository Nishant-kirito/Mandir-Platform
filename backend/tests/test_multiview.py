import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app
from app.pipeline.multiview import apply_details, stitch_front
from app.pipeline.vectorize import extract_contours, filter_lattice, hole_like

from .conftest import PARTS, FakeSegmenter, encode, make_mandir_image


def textured_mandir(scale: int = 2) -> np.ndarray:
    """The synthetic mandir with seeded surface texture so feature matching has something to lock onto."""
    img = make_mandir_image()
    rng = np.random.default_rng(3)
    for _ in range(900):
        x, y = rng.integers(0, img.shape[1]), rng.integers(0, img.shape[0])
        r = int(rng.integers(1, 3))
        cv2.circle(img, (int(x), int(y)), r, tuple(int(v) for v in rng.integers(60, 200, 3)), -1)
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    # Re-draw the lattice crisply so hole contours stay clean after resizing.
    for row, y in enumerate(range(205, 380, 15)):
        for col, x in enumerate(range(160, 245, 15)):
            if not (1 <= col <= 4 and 2 <= row <= 9):
                cv2.rectangle(img, (x * scale, y * scale), ((x + 9) * scale, (y + 9) * scale), (25, 15, 10), -1)
    return img


def test_stitches_overlapping_partial_front_shots():
    full = textured_mandir()
    h = full.shape[0]
    top, bottom = full[: int(h * 0.62)], full[int(h * 0.38):]
    pano = stitch_front([top, bottom])
    assert abs(pano.shape[0] - h) / h < 0.1 and abs(pano.shape[1] - full.shape[1]) / full.shape[1] < 0.1


def test_close_up_replaces_motifs_in_its_region():
    front = textured_mandir(scale=1)
    roi = (0, 0, front.shape[1], front.shape[0])
    motifs = filter_lattice(extract_contours(front, roi), roi)
    holes = hole_like(front, motifs)

    big = textured_mandir(scale=3)  # same scene photographed closer
    x0, y0, x1, y1 = (v * 3 for v in PARTS["lattice"])
    detail = big[y0 - 30 : y1 + 30, x0 - 30 : x1 + 30]
    merged, merged_holes, res = apply_details(front, motifs, holes, [detail])
    assert res.applied == 1 and res.added > 0 and res.replaced > 0 and not res.warnings
    lx0, ly0, lx1, ly1 = PARTS["lattice"]
    added = merged[-res.added:]
    for path in added:  # close-up contours land back on the lattice in front-image pixels
        cx, cy = np.mean(path, axis=0)
        assert lx0 - 15 <= cx <= lx1 + 15 and ly0 - 15 <= cy <= ly1 + 15
    assert len(merged_holes) == len(merged)

    unrelated = np.full((300, 300, 3), 128, np.uint8)
    _, _, res2 = apply_details(front, motifs, holes, [unrelated])
    assert res2.applied == 0 and res2.warnings


def test_multi_photo_job_and_frame_override(settings):
    from .test_api import _wait

    full = textured_mandir(scale=1)
    h = full.shape[0]
    files = [
        ("file", ("top.png", encode(full[: int(h * 0.62)]), "image/png")),
        ("file", ("bottom.png", encode(full[int(h * 0.38):]), "image/png")),
        ("side", ("side.png", encode(full[:, : int(full.shape[1] * 0.4)]), "image/png")),
        ("details", ("close.png", encode(textured_mandir(scale=3)[600:1050, 450:760]), "image/png")),
    ]
    form = {"width_mm": "900", "height_mm": "1200", "depth_mm": "450", "material_thickness": "25"}
    with TestClient(create_app(settings, FakeSegmenter())) as client:
        resp = client.post("/jobs", files=files, data=form)
        assert resp.status_code == 202, resp.text
        job = _wait(client, resp.json()["id"])
        assert job["status"] == "succeeded", job
        result = job["result"]
        assert {p["name"] for p in result["photos"]} == {"source.jpg", "side.jpg", "detail_1.jpg"}
        assert result["depth_estimate_mm"] and result["depth_estimate_mm"] > 0
        assert any("Stitched 2 front photos" in w for w in result["warnings"])

        # The user tightens the mandir frame: calibration (mm per px) changes accordingly.
        parts = [{k: p[k] for k in ("id", "label", "source", "shape", "polygon_px")} for p in result["detected_parts"]]
        x0, y0, x1, y1 = result["calibration"]["subject_bbox_px"]
        new = client.put(f"/jobs/{job['id']}/parts", json={"parts": parts, "frame_px": [x0, y0, x1, (y0 + y1) / 2]})
        assert new.status_code == 200
        cal = new.json()["result"]["calibration"]
        assert cal["subject_bbox_px"][3] < y1 and cal["mm_per_px_y"] > result["calibration"]["mm_per_px_y"] * 1.8
        bad = client.put(f"/jobs/{job['id']}/parts", json={"parts": parts, "frame_px": [10, 10, 12, 12]})
        assert bad.status_code == 422

        # Accepting the side photo's depth (or fixing a size typo) re-renders without re-uploading.
        params = {**result["parameters"], "depth_mm": result["depth_estimate_mm"]}
        resized = client.put(f"/jobs/{job['id']}/parts", json={"parts": parts, "parameters": params}).json()["result"]
        assert resized["parameters"]["depth_mm"] == result["depth_estimate_mm"]
        side_panel = next(p for p in resized["cut_parts"] if p["name"] == "left_side_panel")
        assert side_panel["width_mm"] == result["depth_estimate_mm"]
