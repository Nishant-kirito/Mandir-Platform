import numpy as np
import pytest

from app.design.inventory import FigureCount, StructureInventory, read_inventory, reconcile
from app.schemas import DesignParams


def inv(**kw):
    base = dict(style="open_shrine", pillars=2, drawers_across=1, drawers_down=1, has_canopy=True, has_crown=True, crown_is_pierced=True,
                has_valance_jaali=True, back_panel="mandala_or_medallion", back_artwork="peacock feather in a disc",
                figures=[FigureCount(kind="elephant", count=2)], lettering_text="none", notes="")
    base.update(kw)
    return StructureInventory(**base)


class _Parsed:
    def __init__(self, out, stop="end_turn"):
        self.parsed_output, self.stop_reason = out, stop


class FakeClient:
    """Stands in for anthropic.Anthropic: records the call and returns a canned, already-validated inventory."""

    def __init__(self, out=None, stop="end_turn", raises=None):
        self.calls, self._out, self._stop, self._raises = [], out, stop, raises
        self.messages = self

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self._raises:
            raise self._raises
        return _Parsed(self._out, self._stop)


IMG = np.full((300, 200, 3), 180, np.uint8)


def test_reads_the_photo_once_sends_only_the_image_and_caches_the_result(tmp_path):
    client = FakeClient(inv())
    first = read_inventory(IMG, tmp_path, client=client)
    again = read_inventory(IMG, tmp_path, client=client)          # same photo: served from the job's cache
    assert first == again and len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5" and call["output_format"] is StructureInventory
    kinds = [b["type"] for b in call["messages"][0]["content"]]
    assert kinds == ["image", "text"]                              # nothing but the photo and the fixed question
    assert (tmp_path / "inventory.json").exists()
    assert read_inventory(IMG + 1, tmp_path, client=FakeClient(inv(pillars=4))).pillars == 4   # a different photo is a miss


@pytest.mark.parametrize("client", [FakeClient(raises=RuntimeError("no credentials")), FakeClient(None), FakeClient(inv(), stop="refusal")])
def test_any_failure_declined_or_empty_answer_leaves_the_fit_alone(client, tmp_path):
    assert read_inventory(IMG, tmp_path, client=client) is None


def test_vision_counts_replace_a_fit_that_read_steps_as_five_drawers():
    fit = DesignParams(width_mm=900, height_mm=1200, drawers_across=1, drawers_down=5)
    out, evidence = reconcile(fit, inv(drawers_across=1, drawers_down=1))
    assert (out.drawers_across, out.drawers_down) == (1, 1) and fit.drawers_down == 5       # the input is untouched
    assert any("drawers" in e.name and "used vision" in e.value for e in evidence)
    names = {e.name for e in evidence}
    assert {"vision: structure", "vision: back panel", "vision: figures"} <= names


def test_agreeing_readings_change_nothing_but_record_what_was_seen():
    fit = DesignParams(width_mm=900, height_mm=1200, drawers_across=2, drawers_down=1)
    out, evidence = reconcile(fit, inv(drawers_across=2, drawers_down=1, has_crown=False, lettering_text="none"))
    assert out is fit and not any("drawers" in e.name for e in evidence)
