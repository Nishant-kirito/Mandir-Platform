from shapely.geometry import Polygon, box

from app.design import jaali_tile, library, stamps

SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50"><g fill="#000" fill-rule="evenodd">
<path d="M0 0H100V50H0Z M40 10H60V40H40Z"/></g></svg>"""


def test_svg_stamp_keeps_even_odd_holes_and_normalises(tmp_path):
    f = tmp_path / "s.svg"
    f.write_text(SVG)
    s = stamps.make("t/s", "flower", "box", "t/s.svg", "test", "vector", stamps.parse_svg(f), y_down=True)
    assert s.aspect == 2.0 and abs(s.shape.bounds[3] - 1.0) < 1e-9          # unit height
    assert len(s.shape.interiors) == 1                                        # the inner rectangle is a hole
    assert s.min_width_ratio == 0.1                                           # chunky: the measure caps at 0.1 of the height


def test_cutter_check_and_placement(tmp_path):
    f = tmp_path / "s.svg"
    f.write_text(SVG)
    s = stamps.make("t/s", "flower", "box", "t/s.svg", "test", "vector", stamps.parse_svg(f), y_down=True)
    assert stamps.fits_cutter(s, 100, 3) and not stamps.fits_cutter(s, 5, 3)
    placed = stamps.place(s, 500, 300, 40)
    assert abs(placed[0].centroid.x - 500) < 1e-6 and abs(placed[0].bounds[3] - placed[0].bounds[1] - 40) < 1e-6
    assert stamps.catalogue(stamps=[s]) == [s]
    s.quality = "concept"
    assert stamps.catalogue(stamps=[s]) == []                                 # line-art concepts are never cut


def test_jaali_strip_is_tiled_with_a_lattice_the_cutter_can_cut():
    # a library panel: 40 x 40 material with a 2 x 2 grid of 12 mm square cut-outs
    cuts = [box(x, y, x + 12, y + 12) for x in (6, 22) for y in (6, 22)]
    material = box(0, 0, 40, 40)
    for c in cuts:
        material = material.difference(c)
    e = library.Entry("t:grid", "jaali_strip", "t", "vector", 1.0, False, material, 1.0)
    got = jaali_tile.tile_strip(box(0, 0, 100, 400), entries=[e])
    assert got is not None
    entry, shapes, bit = got
    assert entry.id == "t:grid" and bit == 3.0 and len(shapes) >= 8          # tiled along the strip
    assert all(Polygon(s.exterior).within(box(0, 0, 100, 400)) for s in shapes)
    assert jaali_tile.tile_strip(box(0, 0, 10, 400), entries=[e]) is None    # too narrow to hold anything
