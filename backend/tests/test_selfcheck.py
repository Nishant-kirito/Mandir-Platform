from app.pipeline.selfcheck import assess
from app.schemas import Detection, DetectedPart, PartLabel


def part(i, label, x0, y0, x1, y1):
    return DetectedPart(id=f"p{i}", label=PartLabel(label), polygon_px=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def detection(parts):
    return Detection(subject_bbox_px=(100, 100, 900, 900), image_width=1000, image_height=1000, parts=parts, jaali_px=[])


def test_symmetric_complete_parse_has_no_warnings():
    q = assess(detection([part(1, "pillar", 100, 100, 300, 900), part(2, "pillar", 700, 100, 900, 900), part(3, "back_panel", 300, 100, 700, 900)]))
    assert q.coverage > 0.95 and q.symmetry > 0.95 and q.generic == 0 and q.warnings == []
    assert q.by_label == {"pillar": 2, "back_panel": 1}


def test_one_sided_generic_parse_is_flagged():
    q = assess(detection([part(1, "panel", 100, 100, 400, 500)]))
    kinds = " ".join(q.warnings)
    assert q.symmetry < 0.8 and q.generic == 1.0
    assert "symmetric" in kinds and "unlabelled" in kinds and "split into parts" in kinds


def test_unpaired_part_whose_mirror_falls_outside_the_silhouette_is_dropped():
    import numpy as np
    from app.pipeline.symmetry import drop_props

    def rect(x0, x1):
        m = np.zeros((100, 400), bool)
        m[10:90, x0:x1] = True
        return m

    region = rect(60, 340)                      # the mandir silhouette; axis at x = 200
    masks = [rect(100, 130), rect(270, 300), rect(5, 30)]   # a pair, and a lamp left of the body
    out, p = drop_props(masks, [1, 0, None], 199.5, region)
    assert len(out) == 2 and p == [1, 0]
    masks.append(rect(150, 160))                # unpaired but its mirror is inside the silhouette: kept
    out, p = drop_props(masks, [1, 0, None, None], 199.5, region)
    assert len(out) == 3
