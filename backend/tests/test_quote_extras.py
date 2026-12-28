from app.design.build_model import addon_type
from app.design.hybrid import figure_kind
from app.pipeline.quote import plan_production
from app.schemas import AddOn, InlayGroup, MandirParameters, ModelGeometry, NestingRequest
from shapely.geometry import box
import tempfile
from pathlib import Path


def model(**kw):
    return ModelGeometry(revision=1, parameters=MandirParameters(), front_parts=[], structural_parts=[], jaali_mm=[], **kw)


def quote(m, **req):
    with tempfile.TemporaryDirectory() as d:
        return plan_production(m, NestingRequest(**req), Path(d), "n.dxf", lambda n: n).quote


def test_addons_add_their_catalogue_price_and_inlay_adds_resin_and_labour():
    base = quote(model())
    q = quote(model(addons=[AddOn(name="Elephant 1", type="elephant", width_mm=200, height_mm=150),
                            AddOn(name="Pillar capitals", type="pillar_capital", width_mm=90, height_mm=900)],
                    inlay=[InlayGroup(name="red", rgb=(180, 30, 40), patches=10, area_mm2=10000, resin=True),
                           InlayGroup(name="engraved only", rgb=(200, 200, 200), patches=5, area_mm2=50000, resin=False)]),
              addon_prices={"elephant": 1000, "pillar_capital": 2000, "figure": 500}, margin_pct=0)
    assert [a.price for a in q.addons] == [1000, 2000] and q.addon_cost == 3000
    assert len(q.inlay) == 1 and q.inlay[0].resin_ml == 32.5      # 10000 mm2 x 2.5 mm x 1.3 waste
    assert q.inlay_cost == round(32.5 * 5 + 1 * 900 + 150, 2)     # resin + 100 cm2 labour + colour setup
    assert q.total == round(base.subtotal + 3000 + q.inlay_cost, 2)


def test_add_on_kinds_from_position_and_name():
    assert figure_kind(box(0, 100, 200, 250), 1200) == "Elephant"
    assert figure_kind(box(0, 800, 100, 1000), 1200) == "Peacock"
    assert figure_kind(box(0, 500, 100, 600), 1200) == "Figure"
    assert addon_type("Pillar (cast capitals + built-up fluted column)") == "pillar_capital"
    assert addon_type("Elephant 2 (cast resin / 3D-printed add-on)") == "elephant"
