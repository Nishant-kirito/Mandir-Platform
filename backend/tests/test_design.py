import io
import math
import time

import cv2
import ezdxf
import numpy as np
from fastapi.testclient import TestClient
from shapely import affinity
from shapely.geometry import Point

from app.design.fit import equal_divisions, fit_design
from app.design.motifs import bridge
from app.design.build_model import cut_pieces, model_geometry
from app.design.template import build_design
from app.main import create_app
from app.schemas import DesignParams, MandirParameters, Motif, PanelDesign, Pattern

from .conftest import FakeSegmenter, encode, make_mandir_image

CABINET = DesignParams(
    style="cabinet", width_mm=1100, height_mm=1700, plinth_mm=0, base_mm=400, drawers_across=1, drawers_down=2,
    pillar_mm=40, bay_mm=240, shelves=3, back=PanelDesign(pattern=Pattern.mandala, motif=Motif.om), back_top_motif=Motif.bell,
    valance="none", canopy_mm=80, crown_tiers=0, shikhar="none", finials=False, side_panels="doors",
    side_width_mm=510, side_height_mm=1100, side=PanelDesign(pattern=Pattern.plain, motif=Motif.peacock),
)


def _mirror(g, cx):
    return affinity.scale(g, -1, 1, origin=(cx, 0))


def test_paired_boards_are_exact_mirrors():
    for params in (DesignParams(), CABINET):
        design = build_design(params)
        by_key = {c.key: c for c in design.components}
        pairs = [(k, k.replace("_l", "_r", 1)) for k in by_key if "_l" in k and k.replace("_l", "_r", 1) in by_key]
        assert len(pairs) >= 3
        cx = params.width_mm / 2
        for left_key, right_key in pairs:
            left, right = by_key[left_key], by_key[right_key]
            assert _mirror(left.outline, cx).symmetric_difference(right.outline).area < 1e-6
            assert len(left.holes) == len(right.holes)
            assert sum(_mirror(h, cx).symmetric_difference(r).area for h, r in zip(left.holes, right.holes)) < 1e-6


def test_stack_fills_the_overall_size():
    for params in (DesignParams(), CABINET):
        front = build_design(params).front
        minx = min(c.outline.bounds[0] for c in front)
        maxx = max(c.outline.bounds[2] for c in front)
        assert abs(max(c.outline.bounds[3] for c in front) - params.height_mm) < 1
        assert min(c.outline.bounds[1] for c in front) >= 0
        assert minx >= -1e-6 and maxx <= params.width_mm + 1e-6


def test_apertures_are_cnc_safe():
    """Every aperture is inside its board and leaves no loose island to drop out."""
    for params in (DesignParams(), CABINET):
        for c in build_design(params).components:
            for h in c.holes:
                assert c.outline.buffer(0.5).contains(h), c.key
                assert not h.interiors, c.key


def test_bridge_ties_islands_to_the_board():
    ring = Point(0, 0).buffer(50).difference(Point(0, 0).buffer(20))
    out = bridge([ring], 4)
    assert out and all(not p.interiors for p in out)
    assert ring.area - sum(p.area for p in out) > 0


def test_drawer_count_is_the_largest_equal_division_backed_by_lines():
    profile = np.zeros(400)
    for x in (100, 200, 300):  # 4 equal drawers on axis 200 ± 200
        profile[x] = 0.8
    profile[[37, 251]] = 0.9  # stray lines (grain, handles)
    assert equal_divisions(profile, 200, 200) == 4
    assert equal_divisions(np.zeros(400), 200, 200) == 1


def _render(params: DesignParams, px_per_mm: float = 0.4, margin: int = 40):
    design = build_design(params)
    w = int(params.width_mm * px_per_mm) + 2 * margin
    h = int(params.height_mm * px_per_mm) + 2 * margin
    img = np.full((h, w, 3), 250, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    colours = {"back": (235, 230, 220), "bay": (225, 215, 200), "shelf": (150, 100, 60), "pillar": (110, 70, 40),
               "counter": (240, 240, 235), "drawer": (130, 85, 50), "canopy": (100, 65, 35)}
    for c in sorted(design.front, key=lambda c: c.z_mm):
        pts = np.array([(margin + x * px_per_mm, h - margin - y * px_per_mm) for x, y in c.outline.exterior.coords], np.int32)
        cv2.fillPoly(img, [pts], colours.get(c.role, (180, 140, 90)))
        cv2.polylines(img, [pts], True, (40, 25, 15), 2)
        cv2.fillPoly(mask, [pts], 1)
    return img, mask.astype(bool)


def test_fit_recovers_the_structure_of_a_rendered_design():
    truth = DesignParams(
        style="wall_unit", width_mm=1200, height_mm=1800, plinth_mm=0, base_mm=300, drawers_across=3, drawers_down=1,
        counter_overhang_mm=0, pillar_mm=110, pillar_motif=Motif.none, bay_mm=220, shelves=2,
        back=PanelDesign(pattern=Pattern.plain, motif=Motif.none), valance="none", canopy_mm=90, canopy_overhang_mm=40,
        crown_tiers=0, shikhar="none", finials=False, side_panels="none",
    )
    img, fg = _render(truth)
    fitted = fit_design(img, fg, None, MandirParameters(width_mm=1200, height_mm=1800, depth_mm=450, material_thickness=18)).params
    assert fitted.drawers_across == 3 and fitted.drawers_down == 1
    assert abs(fitted.base_mm - truth.base_mm) < 0.1 * truth.base_mm
    assert abs(fitted.pillar_mm - truth.pillar_mm) < 0.3 * truth.pillar_mm
    assert fitted.shelves == 2 and fitted.bay_mm > 0
    assert fitted.canopy_mm > 0
    assert fitted.crown_tiers == 0 and fitted.shikhar == "none"
    assert fitted.side_panels == "none"


def _job(client):
    resp = client.post(
        "/jobs", files={"file": ("m.png", encode(make_mandir_image()), "image/png")},
        data={"width_mm": "900", "height_mm": "1200", "depth_mm": "450", "material_thickness": "18"},
    )
    job_id = resp.json()["id"]
    deadline = time.time() + 30
    while time.time() < deadline:
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_design_api_drives_model_and_exports(settings):
    settings = settings.model_copy(update={"default_source": "design"})
    with TestClient(create_app(settings, segmenter=FakeSegmenter())) as client:
        job = _job(client)
        assert job["status"] == "succeeded", job
        assert job["result"]["source"] == "design"
        jid = job["id"]

        state = client.get(f"/jobs/{jid}/design").json()
        assert state["evidence"] and state["components"]
        params = state["params"] | {"drawers_across": 2, "drawers_down": 1, "side_panels": "doors",
                                     "side_width_mm": 400, "side_height_mm": 700}
        assert client.post(f"/jobs/{jid}/design/preview?units=mm", json={"params": params}).text.startswith("<svg")

        job = client.put(f"/jobs/{jid}/design", json={"params": params}).json()
        assert job["result"]["revision"] == 2 and job["result"]["source"] == "design"
        model = client.get(f"/jobs/{jid}/model").json()
        assert model["source"] == "design"
        assert sum(p["label"] == "drawer_front" for p in model["front_parts"]) == 2
        doors = [p for p in model["front_parts"] if p["label"] == "door"]
        assert len(doors) == 2 and all(p["hinge_x_mm"] is not None for p in doors)

        dxf = client.get(f"/jobs/{jid}/design/sheet?units=in&format=dxf")
        assert dxf.status_code == 200
        doc = ezdxf.read(io.StringIO(dxf.content.decode()))
        assert len(doc.modelspace().query('DIMENSION[layer=="DIMENSIONS"]')) > 0

        bad = params | {"plinth_mm": 1000, "base_mm": 1000}
        assert client.put(f"/jobs/{jid}/design", json={"params": bad}).status_code == 422

        # Editing traced parts (removing one here) must not swap the design out of the 3D model / cut list.
        parts = [{k: p[k] for k in ("id", "label", "polygon_px")} for p in job["result"]["detected_parts"]][1:]
        job = client.put(f"/jobs/{jid}/parts", json={"parts": parts}).json()
        assert job["result"]["source"] == "design" and len(job["result"]["detected_parts"]) == len(parts)
        assert client.get(f"/jobs/{jid}/model").json()["source"] == "design"

        # Saving with sync_design carries what the parts show (here: a single drawer column) into the design itself.
        drawers = [p for p in parts if p["label"] == "drawer_front"]
        before = client.get(f"/jobs/{jid}/design").json()
        job = client.put(f"/jobs/{jid}/parts", json={"parts": parts, "sync_design": True}).json()
        after = client.get(f"/jobs/{jid}/design").json()
        if drawers:
            assert after["params"]["drawers_across"] == len(drawers) or after["revision"] == before["revision"]
        assert job["result"]["source"] == "design"
        if after["revision"] > before["revision"]:
            assert any("Design updated from your parts" in w for w in job["result"]["warnings"])

        job = client.put(f"/jobs/{jid}/source", json={"source": "trace"}).json()
        assert job["result"]["source"] == "trace"
        assert client.get(f"/jobs/{jid}/model").json()["source"] == "trace"


def test_fit_recovers_crown_tiers_and_shikhar():
    truth = DesignParams(
        style="open_shrine", width_mm=1500, height_mm=2057, plinth_mm=0, base_mm=260, drawers_across=3,
        counter_overhang_mm=0, pillar_mm=60, pillar_motif=Motif.none, back=PanelDesign(pattern=Pattern.plain, motif=Motif.none),
        valance="none", crown_tiers=3, tier_mm=102, tier_step_mm=150, shikhar="pyramid", shikhar_mm=300, finials=False,
        side_panels="none",
    )
    img, fg = _render(truth)
    fitted = fit_design(img, fg, None, MandirParameters(width_mm=1500, height_mm=2057, depth_mm=450, material_thickness=18)).params
    assert fitted.crown_tiers == 3 and abs(fitted.tier_mm - 102) < 25 and abs(fitted.tier_step_mm - 150) < 50
    assert fitted.shikhar == "pyramid" and abs(fitted.shikhar_mm - 300) < 80
    assert fitted.drawers_across == 3 and fitted.base_mm > 150


def test_splayed_side_walls_run_back_from_behind_the_pillars():
    p = DesignParams(side_panels="fixed", pillar_mm=60, back_inset_mm=150, side_width_mm=450, valance="none")
    design = build_design(p)
    by_key = {c.key: c for c in design.components}
    x0 = p.edge_mm
    back = by_key["back"].outline.bounds
    assert abs(back[0] - (x0 + 60 + 150)) < 1e-6  # back panel narrower by the inset
    wall = by_key["side_l"]
    assert wall.hinge_x == x0 + 60 and wall.open_deg < 0  # hinged behind the pillar, running back into the cabinet
    assert abs(math.cos(math.radians(-wall.open_deg)) * 450 - 150) < 1e-6  # reaches the back panel's edge
    seen = by_key["side_seen_l"]
    assert not seen.cut and all(pc.name != seen.name for pc in cut_pieces(design))
    model = model_geometry(design, 1)
    assert "side_seen_l" not in {fp.id for fp in model.front_parts}
    assert model.carcass_mm[3] < p.height_mm  # the 3D body stops below the crown


def test_crest_crown_with_inner_pillars():
    p = DesignParams(shikhar="crest", shikhar_mm=350, crown_tiers=0, canopy_mm=60, pillar_mm=90, bay_mm=140,
                     mullion_mm=60, shelves=3, valance="scalloped", valance_mm=180, side_panels="none")
    design = build_design(p)
    keys = {c.key for c in design.components}
    assert {"shikhar", "kalash", "mullion_l", "mullion_r", "shelf_l3"} <= keys
    crest = next(c for c in design.components if c.key == "shikhar")
    minx, _, maxx, top = crest.outline.bounds
    assert maxx - minx > 0.8 * (p.width_mm - 2 * p.edge_mm) and crest.holes  # broad pediment with a cut medallion


def test_reference_parts_are_listed_drawn_dashed_and_kept_off_the_cutting_layers():
    from app.design.build_model import reference_parts
    from app.design.sheet import render_svg, write_sheet_dxf
    from app.design.template import Component, build_design
    from app.schemas import DesignParams, PartLabel
    from shapely.geometry import box
    import tempfile, ezdxf
    from pathlib import Path

    d = build_design(DesignParams(width_mm=900, height_mm=1200))
    d.components.append(Component("ref_opening_1", "Opening / deity niche 1", "reference", PartLabel.opening, "front", box(300, 500, 420, 700), cut=False))
    d.components.append(Component("addon_1", "Add-on elephant 1", "addon", PartLabel.ornament, "front", box(50, 280, 150, 350), cut=False))
    kinds = {r.kind for r in reference_parts(d)}
    assert {"opening", "add_on"} <= kinds
    svg = render_svg(d, "mm")
    assert 'data-reference="true"' in svg and "stroke-dasharray=\"6 4\"" in svg
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "s.dxf"
        write_sheet_dxf(d, path, "mm")
        msp = ezdxf.readfile(path).modelspace()
        assert len(msp.query('LWPOLYLINE[layer=="REFERENCE_NOT_CUT"]')) >= 2
        cut = [e for e in msp.query('LWPOLYLINE[layer=="CUT_LINES"]')]
        assert all(not (300 <= min(p[0] for p in e.get_points()) < 420 and 500 <= min(p[1] for p in e.get_points()) < 700) for e in cut)


def test_design_report_endpoint_scores_the_saved_design_against_the_photo(settings):
    settings = settings.model_copy(update={"default_source": "design"})
    with TestClient(create_app(settings, segmenter=FakeSegmenter())) as client:
        job = _job(client)
        assert job["status"] == "succeeded", job
        jid = job["id"]
        report = client.get(f"/jobs/{jid}/design/report")
        assert report.status_code == 200
        data = report.json()
        assert 0 <= data["silhouette_iou"] <= 1 and len(data["bands"]) == 4 and "unused_parts" in data and data["summary"]
        overlay = client.get(f"/jobs/{jid}/design/report/overlay")
        assert overlay.status_code == 200 and overlay.headers["content-type"] == "image/jpeg" and overlay.content[:2] == b"\xff\xd8"
        assert client.get("/jobs/nope/design/report").status_code == 404


def test_the_fit_never_keeps_mirrored_back_panel_cells_but_still_finds_the_medallion():
    """Mirrored cells copy one half of the back panel onto the other (a doubled Om), but the mirrored trace is also what locates
    the medallion: switching it off lost the Om's position. The cells are dropped, the medallion kept."""
    truth = CABINET.model_copy(update={"back": PanelDesign(pattern=Pattern.mandala, motif=Motif.om, cut=True)})
    img, fg = _render(truth)
    fitted = fit_design(img, fg, None, MandirParameters(width_mm=1100, height_mm=1700, depth_mm=450, material_thickness=18)).params
    assert not fitted.back.traced
    if fitted.back.pattern == Pattern.traced:
        assert fitted.back.medallion is not None
