"""The workshop CAD drawing as ground truth (tests/golden/cad_marble/cad.json, frozen from the drawing's vector PDF)."""
import pytest
from shapely.ops import unary_union

from app.design.hybrid import traced_design
from app.design.sync import apply_valid
from app.design.template import build_design
from app.eval import cad, cad_score
from app.eval.golden import GOLDEN_DIR, build

CAD = GOLDEN_DIR / "cad_marble" / "cad.json"


@pytest.fixture(scope="module")
def drawing():
    return cad.load(CAD)


def test_geometry_read_from_the_drawing_agrees_with_its_dimension_labels(drawing):
    """Nothing is typed in: sizes, counts and widths come from the boards, and match what the drawing's labels say."""
    got, lab = cad.params_from_cad(drawing), drawing["labels"]
    assert got["width_mm"] / 25.4 == pytest.approx(lab["width"], rel=0.01)
    assert got["height_mm"] / 25.4 == pytest.approx(lab["height"], rel=0.01)
    assert got["depth_mm"] / 25.4 == pytest.approx(lab["depth"], rel=0.01)
    assert (got["drawers_across"], got["drawers_down"]) == (2, 2)
    assert got["shelves"] == 3
    assert (got["width_mm"] - 2 * (got["pillar_mm"] + got["bay_mm"] + got["mullion_mm"])) / 25.4 == pytest.approx(21.1, rel=0.05)   # back panel


def test_cad_parameters_give_the_drawings_structure():
    drawing = cad.load(CAD)
    design0, det, rec, photo, frame = build("marble")
    params, _ = apply_valid(rec.params, cad.params_from_cad(drawing))
    design = traced_design(build_design(params), det, photo, frame)
    s = cad_score.score_against_cad(design, drawing)
    assert s["drawers"] == (4, 4)
    assert abs(s["cabinet_top"][0] - s["cabinet_top"][1]) < 0.03
    assert s["silhouette_iou"] >= 0.6


def test_traced_boards_leave_the_pillar_columns_alone():
    """Structure first: nothing traced is laid over a pillar's reserved column (the pillar itself is never cut)."""
    for name in ("marble", "cabinet_om", "carved_crown"):
        design, *_ = build(name)
        pillars = [c.outline for c in design.components if c.view == "front" and c.role == "pillar"]
        if not pillars:
            continue
        column = unary_union(pillars)
        for c in design.components:
            if c.view == "front" and c.role == "traced":
                assert c.outline.intersection(column).area <= 0.02 * column.area, f"{name}: {c.key} lies over a pillar"
