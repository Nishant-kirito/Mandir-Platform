import cv2
import numpy as np
from shapely.geometry import box

from app.design.template import Component, Design
from app.eval.score import score
from app.schemas import DesignParams, DetectedPart, Detection, PartLabel

W, H = 900, 1200
FRAME = (0.0, 0.0, float(W), float(H))
PARAMS = DesignParams(width_mm=W, height_mm=H)


def photo():
    """A dark board with a 6 x 4 grid of white squares in its upper half: 1 px = 1 mm."""
    img = np.full((H, W, 3), 245, np.uint8)
    cv2.rectangle(img, (100, 100), (800, 1100), (70, 60, 50), -1)
    for r in range(6):
        for c in range(4):
            x, y = 160 + 160 * c, 160 + 120 * r
            cv2.rectangle(img, (x, y), (x + 70, y + 60), (240, 240, 235), -1)
    return img


def detection():
    rect = [(100, 100), (800, 100), (800, 1100), (100, 1100)]
    grid = [(150, 150), (780, 150), (780, 790), (150, 790)]
    parts = [DetectedPart(id="board", label=PartLabel.back_panel, polygon_px=rect),
             DetectedPart(id="scroll", label=PartLabel.scroll, polygon_px=grid)]
    return Detection(subject_bbox_px=(100, 100, 800, 1100), image_width=W, image_height=H, parts=parts, jaali_px=[], silhouette_px=rect)


def design(holes):
    # millimetres, y up: the photo's board spans x 100..800, y (1200-1100)..(1200-100)
    outline = box(100, 100, 800, 1100)
    comp = Component("back", "Back", "back", PartLabel.back_panel, "front", outline, holes=holes)
    return Design(PARAMS, [comp], [])


def squares():
    return [box(160 + 160 * c, H - (160 + 120 * r) - 60, 160 + 160 * c + 70, H - (160 + 120 * r)) for r in range(6) for c in range(4)]


def test_a_flat_block_matches_the_outline_but_scores_poorly_on_detail_and_leaves_the_ornate_part_unused():
    report, overlay = score(design([]), detection(), FRAME, photo())
    assert report.silhouette_iou > 0.95
    assert report.detail_recall < 0.2
    assert "scroll" in [u.id for u in report.unused_parts] and report.part_recall < 0.5
    assert any("detail" in line or "parts" in line for line in report.summary)
    assert overlay.shape == (H, W, 3)


def test_a_design_with_the_photos_cut_lines_scores_high_on_detail_and_uses_the_part():
    report, _ = score(design(squares()), detection(), FRAME, photo())
    assert report.detail_recall > 0.8 and report.detail_precision > 0.8
    assert not report.unused_parts and report.part_recall == 1.0


def test_a_design_missing_the_crown_band_is_flagged_in_the_top_band():
    img = photo()
    rect = [(100, 100), (800, 100), (800, 1100), (100, 1100)]
    det = Detection(subject_bbox_px=(100, 100, 800, 1100), image_width=W, image_height=H, parts=[], jaali_px=[], silhouette_px=rect)
    short = Design(PARAMS, [Component("back", "Back", "back", PartLabel.back_panel, "front", box(100, 100, 800, 800))], [])  # stops 300 mm short of the top
    report, _ = score(short, det, FRAME, img)
    top = report.bands[0]
    assert top.iou < 0.6 and report.missing_share > 0.2
    assert "outline" in " ".join(report.summary)
