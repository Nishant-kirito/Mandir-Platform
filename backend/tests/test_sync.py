from app.design.sync import params_from_parts
from app.pipeline.calibration import PixelToMM
from app.schemas import DesignParams, DetectedPart, PartLabel

W, H = 900.0, 1200.0
CAL = PixelToMM((0, 0, 900, 1200), W, H)   # 1 px = 1 mm, y flipped


def part(i, label, x0, y0, x1, y1, source="user"):
    return DetectedPart(id=f"p{i}", label=PartLabel(label), source=source, polygon_px=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def test_added_pillars_and_drawers_in_the_editor_update_the_design():
    parts = [
        part(1, "pillar", 0, 100, 90, 900), part(2, "pillar", 810, 100, 900, 900),          # outer pillars 90 mm
        part(3, "pillar", 200, 200, 240, 800), part(4, "pillar", 660, 200, 700, 800),        # inner pillars 40 mm
        part(5, "drawer_front", 100, 950, 300, 1100), part(6, "drawer_front", 350, 950, 550, 1100),
        part(7, "drawer_front", 600, 950, 800, 1100), part(8, "drawer_front", 100, 1110, 800, 1190),   # a second row
        part(9, "shelf", 100, 400, 200, 420), part(10, "shelf", 100, 500, 200, 520), part(11, "shelf", 700, 400, 800, 420),
        part(12, "shelf", 700, 500, 800, 520),
    ]
    base = DesignParams(width_mm=W, height_mm=H, pillar_mm=76, mullion_mm=0, drawers_across=2, drawers_down=1, shelves=0)
    new, notes = params_from_parts(base, parts, CAL)
    assert new.pillar_mm == 90 and new.mullion_mm == 40
    assert new.drawers_across == 3 and new.drawers_down == 2
    assert new.shelves == 2
    assert len(notes) == 5 and base.pillar_mm == 76        # the input is untouched


def test_nothing_changes_when_the_parts_say_nothing_about_a_board_type():
    base = DesignParams(width_mm=W, height_mm=H, drawers_across=4, shelves=3)
    new, notes = params_from_parts(base, [part(1, "crown", 0, 0, 900, 80)], CAL)
    assert new is base and notes == []


def test_the_parsers_own_labels_never_overrule_the_fit():
    """On a cabinet the parser calls the doors 'pillar'. Syncing from those once set pillar_mm to 188 and wrote an invalid design."""
    doors = [part(1, "pillar", 0, 100, 188, 900, "auto"), part(2, "pillar", 712, 100, 900, 900, "auto"),
             part(3, "drawer_front", 100, 950, 800, 1100, "auto")]
    base = DesignParams(width_mm=W, height_mm=H, style="cabinet", pillar_mm=24, drawers_across=1, drawers_down=2, shelves=3)
    new, notes = params_from_parts(base, doors, CAL)
    assert new is base and notes == []


def test_a_cabinet_never_takes_pillar_widths_from_parts_even_if_edited():
    edited = [part(1, "pillar", 0, 100, 188, 900), part(2, "pillar", 712, 100, 900, 900)]
    base = DesignParams(width_mm=W, height_mm=H, style="cabinet", pillar_mm=24)
    assert params_from_parts(base, edited, CAL)[0].pillar_mm == 24


def test_changes_that_would_make_the_design_invalid_are_dropped_not_saved():
    from app.design.sync import apply_valid

    base = DesignParams(width_mm=W, height_mm=H, bay_mm=226.6, pillar_mm=24)
    out, kept = apply_valid(base, {"pillar_mm": 188.4, "drawers_across": 2})       # 188 + bays leaves < 100 mm for the back panel
    assert out.pillar_mm == 24 and kept == {"drawers_across": 2}
    DesignParams.model_validate(out.model_dump())                                  # what is returned always reloads
