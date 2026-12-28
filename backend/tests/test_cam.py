import io
import re
import time
import zipfile

from fastapi.testclient import TestClient

from shapely.geometry import Point, Polygon, box

from app.main import create_app
from app.pipeline.cam import generate_cam
from app.schemas import CamRequest, MachineSettings, NestedSheet, NestingRequest, PlacedPiece

from .conftest import FakeSegmenter, encode, make_mandir_image

T = 18.0
PART = box(100, 100, 400, 300)
HOLE = box(200, 150, 240, 190)        # 40 mm aperture: cut with the 6 mm bit
TINY = box(300, 150, 304, 154)        # 4 mm aperture: narrower than the bit
CARVE = Point(330, 250).buffer(20)    # carving pocket


def _ring(p):
    return [(x, y) for x, y in list(p.exterior.coords)[:-1]]


def _sheet():
    piece = PlacedPiece(
        name="panel", label="panel", x_mm=100, y_mm=100, rotated=False, outline_mm=_ring(PART),
        holes_mm=[_ring(HOLE), _ring(TINY)], carving_mm=[_ring(CARVE)],
    )
    return NestedSheet(index=1, material_id="m", material_name="ply", thickness_mm=T, width_mm=1220, height_mm=610,
                       utilisation=0.1, pieces=[piece])


def _moves(text):
    """Cutting moves as (x, y, z) after each line, following modal X/Y/Z like a controller."""
    x = y = 0.0
    z = 10.0
    out = []
    for line in text.splitlines():
        if line.startswith("("):
            continue
        for axis, v in re.findall(r"([XYZ])(-?\d+\.?\d*)", line):
            if axis == "X":
                x = float(v)
            elif axis == "Y":
                y = float(v)
            else:
                z = float(v)
        if line.startswith("G1"):
            out.append((x, y, z))
    return out


def test_gcode_profiles_pockets_and_tabs(tmp_path):
    req = CamRequest(nesting=NestingRequest(tool_diameter_mm=6, pass_depth_mm=6), machine=MachineSettings())
    res = generate_cam([_sheet()], req, 1, tmp_path / "gcode.zip", lambda n: n)
    ops = {o.kind: o for o in res.sheets[0].operations}
    assert list(ops) == ["pocket", "inside", "outside"]  # carve first, inside before outside
    assert ops["outside"].passes == 4 and ops["inside"].paths == 1
    assert any("narrower than the 6 mm cutter" in w for w in res.warnings)

    zf = zipfile.ZipFile(tmp_path / "gcode.zip")
    files = {n: zf.read(n).decode() for n in zf.namelist()}
    assert "SETUP.txt" in files and all(t.isascii() for t in files.values())

    outside = _moves(files[ops["outside"].file])
    cut = [(x, y) for x, y, z in outside if z <= -T]
    assert min(z for *_, z in outside) == -(T + 0.5)
    # The cutter centre runs exactly one radius outside the part: never into it.
    assert all(abs(PART.exterior.distance(Point(p)) - 3) < 0.05 and not PART.contains(Point(p)) for p in cut)
    assert any(abs(z - -(T - 3)) < 1e-6 for *_, z in outside)  # lifts over holding tabs on the last passes
    # Conventional milling: outside profile runs clockwise.
    assert not Polygon(res.sheets[0].toolpaths[-1].points).exterior.is_ccw

    inside = [(x, y) for x, y, z in _moves(files[ops["inside"].file]) if z < 0]
    assert all(HOLE.contains(Point(p)) and abs(HOLE.exterior.distance(Point(p)) - 3) < 0.05 for p in inside)

    pocket = _moves(files[ops["pocket"].file])
    assert all(CARVE.buffer(0.01).contains(Point(x, y)) for x, y, z in pocket if z < 0)
    assert min(z for *_, z in pocket) == -2.0


def test_mach3_post_and_no_tabs(tmp_path):
    req = CamRequest(machine=MachineSettings(post="mach3", tabs=False))
    res = generate_cam([_sheet()], req, 1, tmp_path / "gcode.zip", lambda n: n)
    names = zipfile.ZipFile(tmp_path / "gcode.zip").namelist()
    assert all(n.endswith(".tap") for n in names if n != "SETUP.txt")
    text = zipfile.ZipFile(tmp_path / "gcode.zip").read(res.sheets[0].operations[-1].file).decode()
    assert text.startswith("%") and "Z-15.000" not in text


def test_toolpaths_endpoint_serves_gcode_zip(settings):
    with TestClient(create_app(settings, FakeSegmenter())) as client:
        jid = client.post("/jobs", files={"file": ("m.png", encode(make_mandir_image()), "image/png")}).json()["id"]
        for _ in range(600):
            if client.get(f"/jobs/{jid}").json()["status"] == "succeeded":
                break
            time.sleep(0.05)
        res = client.post(f"/jobs/{jid}/toolpaths", json={"machine": {"post": "grbl"}})
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["sheets"] and body["minutes"] > 0 and body["sheets"][0]["toolpaths"]
        zf = zipfile.ZipFile(io.BytesIO(client.get(body["artifact"]["url"]).content))
        assert "SETUP.txt" in zf.namelist() and any(n.endswith(".nc") for n in zf.namelist())
        bad = client.post(f"/jobs/{jid}/toolpaths", json={"machine": {"spindle_rpm": 10}})
        assert bad.status_code == 422
