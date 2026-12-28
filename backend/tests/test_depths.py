import numpy as np
from shapely.geometry import box

from app.design.build_model import model_geometry
from app.design.depths import apply_depth_overrides, board_depths, estimate_board_depths
from app.design.hybrid import traced_design
from app.design.template import Component, Design, build_design
from app.schemas import DepthOverride, DesignParams, PartLabel

PARAMS = DesignParams(width_mm=900, height_mm=1200, depth_mm=450, thickness_mm=18)


def test_a_depth_override_sets_the_boards_z_and_thickness_in_the_design_and_the_3d_model():
    base = build_design(PARAMS)
    z0 = {c.key: c.z_mm for c in base.components}
    params = PARAMS.model_copy(update={"depth_overrides": {"back": DepthOverride(z_mm=-120.0, depth_mm=30.0)}})
    design = traced_design(build_design(params), None)            # the template-only path applies it too
    back = next(c for c in design.components if c.key == "back")
    assert back.z_mm == -120.0 and back.depth_mm == 30.0
    assert all(c.z_mm == z0[c.key] for c in design.components if c.key != "back")     # nothing else moved
    part = next(p for p in model_geometry(design, 1).front_parts if p.id == "back")
    assert part.z_mm == -120.0 and part.depth_mm == 30.0


def test_a_mirrored_twin_follows_its_originals_override_and_unset_fields_are_left_alone():
    params = PARAMS.model_copy(update={"depth_overrides": {"traced_w1": DepthOverride(z_mm=-40.0)}})
    a = Component("traced_w1", "Wing", "traced", PartLabel.scroll, "front", box(0, 0, 100, 100), z_mm=0.0, depth_mm=18.0)
    b = Component("traced_w1_twin", "Wing (mirrored)", "traced", PartLabel.scroll, "front", box(800, 0, 900, 100), z_mm=0.0, depth_mm=18.0)
    apply_depth_overrides(Design(params, [a, b], []))
    assert a.z_mm == b.z_mm == -40.0 and a.depth_mm == b.depth_mm == 18.0


def test_the_estimate_puts_near_boards_at_the_front_and_far_boards_at_the_back_with_less_confidence_where_it_is_uneven():
    hw = (1200, 900)
    comps = [Component("front_board", "Front", "pillar", PartLabel.pillar, "front", box(0, 600, 200, 1100), z_mm=0.0),
             Component("back", "Back", "back", PartLabel.back_panel, "front", box(250, 100, 650, 1100), z_mm=-300.0)]
    design = Design(PARAMS, comps, [])
    depth = np.zeros(hw, np.float32)                               # larger = closer
    depth[100:600, 0:200] = 1.0                                    # the pillar region (photo y = 1200 - mm): near
    depth[100:1100, 250:650] = 0.1                                 # the back: far
    depth[400:700, 300:600] += np.random.default_rng(0).normal(0, 0.3, (300, 300)).astype(np.float32)   # noisy part of the back
    sil = np.ones(hw, bool)
    est = estimate_board_depths(design, depth, (0, 0, 900, 1200), sil, hw)
    assert est["front_board"][0] > -60 and est["back"][0] < -250
    rows = {b.key: b for b in board_depths(design, est)}
    assert rows["back"].suggested_z_mm is None or rows["back"].suggested_z_mm < -250          # a real difference is offered
    assert est["back"][1] <= 0.6 and est["front_board"][1] >= est["back"][1]
    assert estimate_board_depths(design, None, (0, 0, 900, 1200), sil, hw) == {}              # no depth map: no suggestion


def test_design_api_lists_boards_and_saved_depth_overrides_reach_the_model(settings):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests.conftest import FakeSegmenter
    from tests.test_design import _job

    settings = settings.model_copy(update={"default_source": "design"})
    with TestClient(create_app(settings, segmenter=FakeSegmenter())) as client:
        job = _job(client)
        assert job["status"] == "succeeded", job
        jid = job["id"]
        state = client.get(f"/jobs/{jid}/design").json()
        keys = {b["key"] for b in state["boards"]}
        assert "back" in keys and all("z_mm" in b and "depth_mm" in b for b in state["boards"])
        params = state["params"] | {"depth_overrides": {"back": {"z_mm": -200.0, "depth_mm": 24.0}}}
        saved = client.put(f"/jobs/{jid}/design", json={"params": params})
        assert saved.status_code == 200
        model = client.get(f"/jobs/{jid}/model").json()
        back = next(p for p in model["front_parts"] if p["id"] == "back")
        assert back["z_mm"] == -200.0 and back["depth_mm"] == 24.0
        row = next(b for b in client.get(f"/jobs/{jid}/design").json()["boards"] if b["key"] == "back")
        assert row["overridden"] and row["z_mm"] == -200.0
        bad = state["params"] | {"depth_overrides": {"back": {"z_mm": -9999.0}}}
        assert client.put(f"/jobs/{jid}/design", json={"params": bad}).status_code == 422


def test_refit_fits_the_design_again_and_keeps_the_depth_placement_you_set(settings):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests.conftest import FakeSegmenter
    from tests.test_design import _job

    settings = settings.model_copy(update={"default_source": "design"})
    with TestClient(create_app(settings, segmenter=FakeSegmenter())) as client:
        job = _job(client)
        jid = job["id"]
        state = client.get(f"/jobs/{jid}/design").json()
        params = state["params"] | {"depth_overrides": {"back": {"z_mm": -222.0}}}
        assert client.put(f"/jobs/{jid}/design", json={"params": params}).status_code == 200
        before = client.get(f"/jobs/{jid}/design").json()["revision"]
        refit = client.post(f"/jobs/{jid}/design/refit")
        assert refit.status_code == 200 and refit.json()["result"]["source"] == "design"
        after = client.get(f"/jobs/{jid}/design").json()
        assert after["revision"] == before + 1
        assert after["params"]["depth_overrides"]["back"]["z_mm"] == -222.0          # what you set by hand survives
        assert client.post("/jobs/nope/design/refit").status_code == 404
