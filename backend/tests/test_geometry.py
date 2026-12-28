from collections import Counter

import pytest
from pydantic import ValidationError

from app.pipeline.calibration import PixelToMM
from app.pipeline.run import detect
from app.schemas import MandirParameters
from app.services.storage import LocalArtifactStore

from .conftest import PARTS, FakeSegmenter, make_mandir_image


def test_calibration_maps_subject_box_to_mm_with_y_up():
    cal = PixelToMM((100, 50, 300, 450), width_mm=900, height_mm=1200)
    assert cal.point(100, 450) == (0, 0)
    assert cal.point(300, 50) == (900, 1200)


@pytest.mark.parametrize(
    "kwargs",
    [dict(material_thickness=500), dict(depth_mm=20, material_thickness=25), dict(width_mm=-1)],
)
def test_parameters_reject_impossible_dimensions(kwargs):
    with pytest.raises(ValidationError):
        MandirParameters(**kwargs)


def test_detect_labels_every_part_and_keeps_only_lattice_as_jaali():
    detection = detect(make_mandir_image(), FakeSegmenter(), key="t")

    labels = Counter(p.label.value for p in detection.parts)
    assert labels == {
        "crown": 1, "pillar": 2, "shelf": 2, "back_panel": 1, "jaali_insert": 1, "drawer_front": 2,
    }, labels  # duplicate crown and tiny junk dropped

    lx0, ly0, lx1, ly1 = PARTS["lattice"]
    dx0, dy0, dx1, dy1 = PARTS["inlay"]
    see_through = [p for p, h in zip(detection.jaali_px, detection.hole_like) if h]
    inlay = [p for p, h in zip(detection.jaali_px, detection.hole_like) if not h]
    assert len(see_through) >= 24 and len(inlay) >= 8
    for path in detection.jaali_px:  # drawer handles and part edges are not motifs at all
        cx = sum(x for x, _ in path) / len(path)
        cy = sum(y for _, y in path) / len(path)
        in_lattice = lx0 <= cx <= lx1 and ly0 <= cy <= ly1
        in_inlay = dx0 <= cx <= dx1 and dy0 <= cy <= dy1
        assert in_lattice or in_inlay
        if in_lattice:
            assert path in see_through
    # Coloured inlay is overwhelmingly classed as surface decoration (a stray gap contour may look see-through).
    inlay_region = [p for p in detection.jaali_px if dx0 <= sum(x for x, _ in p) / len(p) <= dx1 and dy0 <= sum(y for _, y in p) / len(p) <= dy1]
    assert sum(p in inlay for p in inlay_region) >= 0.85 * len(inlay_region)


@pytest.mark.parametrize("name", ["../secret.txt", "detection.json", "/etc/passwd", "preview.svg/../x"])
def test_store_rejects_unlisted_or_traversal_names(tmp_path, name):
    store = LocalArtifactStore(tmp_path, ["preview.svg"])
    job_id = "8f8f6d1e-8a0c-4c8e-9a43-2a4d6e9b7c11"
    (store.job_dir(job_id) / "preview.svg").write_text("<svg/>")
    (store.job_dir(job_id) / "detection.json").write_text("{}")
    assert store.resolve(job_id, name) is None
    assert store.resolve(job_id, "preview.svg") is not None
    assert store.resolve("../" + job_id, "preview.svg") is None


def _noisy(points, amp=3.0, n=12, seed=0):
    """Densify a closed outline and add tracing noise, like a SAM mask contour."""
    import numpy as np

    rng = np.random.default_rng(seed)
    out = []
    for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]):
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append((x0 + t * (x1 - x0) + rng.uniform(-amp, amp), y0 + t * (y1 - y0) + rng.uniform(-amp, amp)))
    return out


def test_regularize_turns_noisy_traces_into_clean_shapes():
    import math

    from app.pipeline.regularize import regularize

    rect, kind = regularize(_noisy([(100, 100), (300, 100), (300, 160), (100, 160)]), "auto", "drawer_front")
    assert kind == "rectangle" and len(rect.exterior.coords) == 5
    minx, miny, maxx, maxy = rect.bounds
    assert abs(minx - 100) < 5 and abs(maxx - 300) < 5 and abs(miny - 100) < 5 and abs(maxy - 160) < 5

    circle = [(200 + 80 * math.cos(a / 40 * 2 * math.pi), 200 + 80 * math.sin(a / 40 * 2 * math.pi)) for a in range(40)]
    ell, kind = regularize(_noisy(circle, n=2), "auto", "jaali_insert")
    assert kind == "ellipse" and abs(ell.area - math.pi * 80**2) / (math.pi * 80**2) < 0.08

    # A board that looks tapered because of camera perspective is still cut as a rectangle.
    tapered = [(100, 50), (140, 50), (136, 450), (104, 450)]
    assert regularize(_noisy(tapered), "auto", "pillar")[1] == "rectangle"
    assert regularize(tapered, "freeform", "pillar")[1] == "freeform"


def test_snap_edges_aligns_neighbouring_parts():
    from shapely.geometry import box

    from app.pipeline.regularize import snap_edges

    out = snap_edges({"pillar": box(0, 0, 40, 400), "shelf": box(44, 200, 200, 220)}, tol_x=6, tol_y=6)
    assert out["pillar"].bounds[2] == out["shelf"].bounds[0]
    assert out["pillar"].bounds[1] == 0 and out["shelf"].bounds[1] == 200  # far-apart edges untouched
