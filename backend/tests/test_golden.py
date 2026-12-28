"""The regression gate: real jobs, frozen, rebuilt with the current design code and measured against a recorded baseline.

A failure here means a change made a real photo's design worse, or broke a rule (back panel never mirrored, one Om, no
overlapping cuts). If the change is meant to move the numbers, look at them, then run scripts/update_golden_baseline.py."""
import pytest

from app.eval import golden

TOLERANCE = 0.02
NAMES = golden.names()
BASELINE = golden.load_baseline()

pytestmark = pytest.mark.skipif(not NAMES, reason="no golden fixtures")


def test_every_fixture_has_a_baseline():
    assert set(NAMES) == set(BASELINE), "run scripts/update_golden_baseline.py after adding or removing a fixture"


@pytest.mark.parametrize("name", NAMES)
def test_design_quality_has_not_regressed(name):
    now, base = golden.measure(name), BASELINE[name]
    for key in ("outline", "detail", "parts_used", "symmetry"):
        assert now[key] >= base[key] - TOLERANCE, f"{name}: {key} fell from {base[key]} to {now[key]}"
    assert now["composed_boards"] >= base.get("composed_boards", 0), f"{name}: fewer boards carry library patterns ({base.get('composed_boards')} → {now['composed_boards']})"
    assert now["ornate_unfilled"] <= base.get("ornate_unfilled", 99), f"{name}: more ornate boards left without a pattern"
    assert set(now["unpaired"]) <= set(base["unpaired"]), f"{name}: new boards without a mirror twin: {sorted(set(now['unpaired']) - set(base['unpaired']))}"


@pytest.mark.parametrize("name", NAMES)
def test_rules_hold(name):
    now = golden.measure(name)
    assert now["overlapping_cut_pairs"] == 0, f"{name}: cuts or carving overlap (the tool would cut the same path twice)"
    assert now["back_is_asymmetric_flagged"] in (True, None), f"{name}: the back panel is open to mirroring"
    if now["om_pieces_in_medallion"] is not None:
        found, expected, area_ratio = now["om_pieces_in_medallion"]
        assert found == expected, f"{name}: {found} Om pieces in the medallion, expected exactly {expected} (a duplicate or a lost Om)"
        assert abs(area_ratio - 1.0) <= 0.05, f"{name}: the Om's cut area is {area_ratio:.2f}x one library Om (a duplicate or a damaged Om)"


def test_the_gate_actually_fails_when_something_regresses(monkeypatch):
    """Disable the step that turned unused traced parts into boards: the carved-crown fixture must then fall below its baseline."""
    if "carved_crown" not in BASELINE:
        pytest.skip("needs the carved_crown fixture")
    import app.design.hybrid as hybrid

    monkeypatch.setattr(hybrid, "_traced_boards", lambda *a, **k: 0)
    now, base = golden.measure("carved_crown"), BASELINE["carved_crown"]
    assert min(now["detail"] - base["detail"], now["parts_used"] - base["parts_used"]) < -TOLERANCE


def test_the_gate_catches_a_duplicate_om(monkeypatch):
    """Place a second, mirrored copy of the Om beside the first (the bug that returned twice): the Om-piece rule must flag it."""
    if "cabinet_om" not in BASELINE:
        pytest.skip("needs the cabinet_om fixture")
    import app.design.hybrid as hybrid
    from shapely import affinity

    real = hybrid._construct_medallion

    def doubled(board, shapes, p):
        from shapely.geometry import Point

        out = real(board, shapes, p)
        x0, y0, x1, y1 = board.outline.bounds
        mx, my, mr = p.back.medallion
        r = mr * min(x1 - x0, y1 - y0)
        centre = Point(x0 + mx * (x1 - x0), y0 + my * (y1 - y0))
        om = [s for s in out if s.centroid.distance(centre) < 0.75 * r]
        return out + [affinity.translate(affinity.scale(s, -1, 1, origin=s.centroid), 2.0, 0) for s in om]

    monkeypatch.setattr(hybrid, "_construct_medallion", doubled)
    now = golden.measure("cabinet_om")
    found, expected, area_ratio = now["om_pieces_in_medallion"]
    assert found != expected or abs(area_ratio - 1.0) > 0.05 or now["overlapping_cut_pairs"] > 0
