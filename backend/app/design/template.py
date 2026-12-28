"""Parametric mandir template: DesignParams -> boards (front elevation + flat side panels), mirror-exact.

Coordinates are millimetres, x right, y up, origin at the bottom-left of the overall width. Paired parts are
built once on the left and mirrored about the centre line, so the design is symmetric by construction.
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from ..schemas import DesignParams, Motif, PanelDesign, PartLabel, Pattern
from .motifs import bridge, place, polygons
from .patterns import fill_panel, grid, tiled_lattice

DRAWER_GAP_MM = 3.0
BRIDGE_MM = 4.0
SHELF_DEPTH_FRACTION = 0.6
JAALI_GAP_MM = 12.0  # backlight gap between the jaali insert and the plain back board


@dataclass
class Component:
    key: str
    name: str
    role: str
    label: PartLabel
    view: str  # "front" (elevation) or "flat" (laid out beside it, e.g. doors and side panels)
    outline: Polygon
    holes: List[Polygon] = field(default_factory=list)
    carving: List[Polygon] = field(default_factory=list)
    z_mm: float = 0.0  # 3D: front face (0 = front plane, negative = set back)
    depth_mm: Optional[float] = None  # 3D: extrusion depth (None = board thickness)
    # Doors / side panels: closed position on the elevation, hinge line and opening angle for the 3D view.
    closed_dx: float = 0.0
    hinge_x: Optional[float] = None
    open_deg: Optional[float] = None  # > 0 swings out towards the viewer (doors), < 0 runs back into the cabinet
    cut: bool = True  # False: drawn on the elevation only (e.g. a side wall seen at an angle), not a cut piece
    group: Optional[str] = None  # boards with the same group are one cut piece (cut from a single sheet, not joined)
    # Region holding an asymmetric glyph (an Om) that symmetry enforcement must leave exactly as it is.
    protect: Optional[Polygon] = None
    asymmetric: bool = False  # a single artwork (a back-panel feather): never mirrored and not reported as unpaired
    provenance: List[str] = field(default_factory=list)  # ids of the traced parts this board was built from (empty: from the template)

    def translated(self, dx: float) -> Tuple[Polygon, List[Polygon], List[Polygon]]:
        t = lambda g: affinity.translate(g, dx, 0)  # noqa: E731
        return t(self.outline), [t(h) for h in self.holes], [t(c) for c in self.carving]


@dataclass
class Dimension:
    a: Tuple[float, float]
    b: Tuple[float, float]
    offset: float  # perpendicular distance of the dimension line from a-b (sign = side)
    vertical: bool


@dataclass
class Design:
    params: DesignParams
    components: List[Component]
    dims: List[Dimension]
    # Modules bought in or cast rather than cut from sheet: (name, kind, width_mm, height_mm). Listed in the cut list / BOM.
    addons: List[Tuple[str, str, float, float]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    # Coloured inlay read from the photo (see inlay.py): CNC pockets filled with pigmented resin, one group per colour.
    inlay: List = field(default_factory=list)
    # What each board was taken to be and what went on it (see compose.Zone): the plan the ornament follows.
    zones: List = field(default_factory=list)

    @property
    def front(self) -> List[Component]:
        return [c for c in self.components if c.view == "front"]

    @property
    def flat(self) -> List[Component]:
        return [c for c in self.components if c.view == "flat"]


def web_mm(p: DesignParams) -> float:
    """Minimum solid web between apertures: strong enough for the board and wider than a 6 mm cutter."""
    return max(8.0, 0.45 * p.thickness_mm)


def _fill(comp: Component, region: Polygon, design: PanelDesign, bar: float, motif_scale: float = 0.5, mirror: bool = False,
          board: Optional[Polygon] = None) -> None:
    shapes = fill_panel(region, design, bar, motif_scale, mirror, board)
    if design.cut:
        comp.holes += bridge(shapes, BRIDGE_MM)
    else:
        comp.carving += shapes


def _finial(cx: float, y0: float, w: float, h: float) -> Polygon:
    """Turned post: stem, ball and spike."""
    stem = box(cx - w * 0.18, y0, cx + w * 0.18, y0 + h * 0.45)
    collar = box(cx - w * 0.5, y0, cx + w * 0.5, y0 + h * 0.1)
    ball = Point(cx, y0 + h * 0.55).buffer(w * 0.38, 24)
    spike = Polygon([(cx - w * 0.14, y0 + h * 0.55), (cx + w * 0.14, y0 + h * 0.55), (cx, y0 + h)])
    return unary_union([stem, collar, ball, spike])


def _solid(shapes: List[Polygon], close: float) -> Polygon:
    """One cut piece from a motif's parts (kalash leaves, pot, coconut joined by a little material)."""
    joined = unary_union([s.buffer(close, join_style=1) for s in shapes]).buffer(-close, join_style=1)
    pieces = polygons(joined)
    return Polygon(max(pieces, key=lambda p: p.area).exterior) if pieces else Polygon()


def build_design(p: DesignParams) -> Design:
    W, T, D = p.width_mm, p.thickness_mm, p.depth_mm
    bar = web_mm(p)
    e = p.edge_mm
    x0, x1 = e, W - e
    cx = W / 2
    comps: List[Component] = []
    dims: List[Dimension] = []

    def add(c: Component) -> Component:
        if not isinstance(c.outline, Polygon):  # every board is one closed outline
            parts = polygons(c.outline)
            c.outline = max(parts, key=lambda q: q.area) if len(parts) == 1 else unary_union(parts).convex_hull
        comps.append(c)
        return c

    def mirror_of(c: Component, key: str, name: str) -> Component:
        m = lambda g: affinity.scale(g, -1, 1, origin=(cx, 0))  # noqa: E731
        hinge = (2 * cx - c.hinge_x) if c.hinge_x is not None else None
        return add(Component(
            key, name, c.role, c.label, c.view, m(c.outline), [m(h) for h in c.holes], [m(k) for k in c.carving],
            c.z_mm, c.depth_mm, -c.closed_dx, hinge, c.open_deg, c.cut, c.group,
        ))

    # ---- plinth
    y = 0.0
    if p.plinth_mm > 0:
        inset = min(40.0, (x1 - x0) * 0.03)
        add(Component("plinth", "Plinth", "plinth", PartLabel.panel, "front", box(x0 + inset, 0, x1 - inset, p.plinth_mm),
                      z_mm=-inset, depth_mm=max(T, D - 2 * inset)))
        y = p.plinth_mm

    # ---- drawer base
    if p.base_mm > 0:
        n_a, n_d = max(p.drawers_across, 1), p.drawers_down
        g = DRAWER_GAP_MM
        dw = (x1 - x0 - (n_a + 1) * g) / n_a
        dh = (p.base_mm - (n_d + 1) * g) / n_d
        for j in range(n_d):
            for i in range(n_a):
                dx0 = x0 + g + i * (dw + g)
                dy0 = y + g + (n_d - 1 - j) * (dh + g)
                comp = Component(
                    f"drawer_{j + 1}_{i + 1}", f"Drawer {j * n_a + i + 1}" if p.drawers_across else "Base front",
                    "drawer", PartLabel.drawer_front, "front", box(dx0, dy0, dx0 + dw, dy0 + dh),
                )
                if p.drawers_across:  # finger-pull slot near the top edge
                    sw, sh = min(dw * 0.3, 120.0), min(14.0, dh * 0.15)
                    sy = dy0 + dh - max(dh * 0.22, sh * 2)
                    comp.holes.append(box(dx0 + dw / 2 - sw / 2, sy, dx0 + dw / 2 + sw / 2, sy + sh))
                add(comp)
        y += p.base_mm
        ov = p.counter_overhang_mm
        add(Component("counter", "Counter top", "counter", PartLabel.counter_top, "front",
                      box(e - ov, y, W - e + ov, y + T), z_mm=ov, depth_mm=D + ov))
        y += T

    yb = y
    body_h = p.body_height_mm
    yt = yb + body_h
    val_h = p.valance_mm if p.valance != "none" else 0.0
    pw, bay, mul = p.pillar_mm, p.bay_mm, p.mullion_mm if p.bay_mm > 0 else 0.0
    xi0, xi1 = x0 + pw + bay, x1 - pw - bay  # inner edges of the side bays
    inset = p.back_inset_mm if p.side_panels == "fixed" else 0.0
    xb0, xb1 = xi0 + mul + inset, xi1 - mul - inset  # back panel

    # ---- pillars (left built, right mirrored)
    if pw > 0:
        pil = Component("pillar_l", "Left pillar", "pillar", PartLabel.pillar, "front", box(x0, yb, x0 + pw, yt), depth_mm=D,
                        group="front_frame")
        groove = max(2.0, bar * 0.3)
        block = min(pw * 1.1, body_h * 0.12)
        pil.carving += [box(x0 + groove, yb + block, x0 + pw - groove, yb + block + groove),
                        box(x0 + groove, yt - block - groove, x0 + pw - groove, yt - block)]
        if p.pillar_motif != Motif.none:
            size = pw * 0.6
            pitch = size * 1.9
            span = body_h - 2 * block - 2 * bar
            n = max(0, int(span // pitch))
            for k in range(n):
                my = yb + block + bar + (span - n * pitch) / 2 + pitch * (k + 0.5)
                motif = p.pillar_motif
                if p.pillar_motif == Motif.om and k % 2 == 1:
                    motif = Motif.swastika  # alternating Om / swastika strip, as on traditional pillars
                pil.carving += place(motif, x0 + pw / 2, my, size, size)
        add(pil)
        mirror_of(pil, "pillar_r", "Right pillar")
        dims.append(Dimension((x0, yb + body_h * 0.5), (x0 + pw, yb + body_h * 0.5), 0, False))

    # ---- side bays with shelves
    if bay > 0:
        bay_back = Component("bay_l", "Left bay back", "bay", PartLabel.panel, "front", box(x0 + pw, yb, xi0, yt),
                             z_mm=-(D - T))
        add(bay_back)
        mirror_of(bay_back, "bay_r", "Right bay back")
        avail = body_h - val_h
        for k in range(p.shelves):
            sy = yb + avail * (k + 1) / (p.shelves + 1)
            shelf = Component(f"shelf_l{k + 1}", f"Left shelf {k + 1}", "shelf", PartLabel.shelf, "front",
                              box(x0 + pw, sy - T / 2, xi0, sy + T / 2), z_mm=-20, depth_mm=D * SHELF_DEPTH_FRACTION)
            add(shelf)
            mirror_of(shelf, f"shelf_r{k + 1}", f"Right shelf {k + 1}")

    # ---- inner pillars between the side bays and the back panel
    if mul > 0:
        inner = Component("mullion_l", "Left inner pillar", "mullion", PartLabel.pillar, "front", box(xi0, yb, xi0 + mul, yt - val_h),
                          depth_mm=D * 0.6)
        if p.pillar_motif != Motif.none:
            size = mul * 0.55
            span = body_h - val_h - 2 * size
            n = max(0, int(span // (size * 2)))
            inner.carving += [s for k in range(n) for s in place(p.pillar_motif, xi0 + mul / 2, yb + size + span * (k + 0.5) / n, size, size)]
        add(inner)
        mirror_of(inner, "mullion_r", "Right inner pillar")

    # ---- side walls splaying in to a narrower back panel: seen at an angle on the elevation (cut flat, see below)
    if inset > 0:
        seen = Component("side_seen_l", "Left side wall (seen)", "side_seen", PartLabel.opening, "front",
                         box(xi0 + mul, yb, xb0, yt), z_mm=-(D - T) / 2, cut=False)
        add(seen)
        mirror_of(seen, "side_seen_r", "Right side wall (seen)")

    # ---- back panel (jaali insert when it carries a pattern or motif)
    back = p.back
    decorated = back.pattern != Pattern.plain or back.motif != Motif.none
    label = PartLabel.jaali_insert if decorated and back.cut else PartLabel.back_panel
    back_c = Component("back", "Back panel", "back", label, "front", box(xb0, yb, xb1, yt),
                       z_mm=-(D - T) + (JAALI_GAP_MM + T if label == PartLabel.jaali_insert else 0))
    vw, vh = xb1 - xb0, yt - val_h - yb
    m = max(2 * bar, 0.06 * min(vw, vh))
    region = box(xb0 + m, yb + m, xb1 - m, yt - val_h - m)
    traced_back = back.pattern in (Pattern.traced, Pattern.lattice)
    if p.back_top_motif != Motif.none and vh > 0.8 * vw and not traced_back:
        top_h = min(vh * 0.28, vw * 0.45)
        region = box(xb0 + m, yb + m, xb1 - m, yt - val_h - m - top_h)
        n = 5 if vw > 500 else 3
        pitch = (vw - 2 * m) / n
        for k in range(n):
            mx = xb0 + m + pitch * (k + 0.5)
            shapes = place(p.back_top_motif, mx, yt - val_h - m - top_h / 2, pitch * 0.6, top_h * 0.9)
            (back_c.holes.extend(bridge(shapes, BRIDGE_MM)) if back.cut else back_c.carving.extend(shapes))
    if traced_back:
        # The traced cells span the jaali itself; it sits inside a solid frame of about two webs.
        fm = 2.5 * (back.web_mm or bar)
        jaali = box(xb0 + fm, yb + fm, xb1 - fm, yt - val_h - fm)
        _fill(back_c, box(xb0, yb, xb1, yt - val_h), back, bar, board=jaali)
        decorated = False  # filled
    if back.pattern == Pattern.mandala:
        rx0, ry0, rx1, ry1 = region.bounds
        r = min(rx1 - rx0, ry1 - ry0) / 2
        region = box((rx0 + rx1) / 2 - r, (ry0 + ry1) / 2 - r, (rx0 + rx1) / 2 + r, (ry0 + ry1) / 2 + r)
    if decorated and region.area > 0:
        _fill(back_c, region, back, bar, motif_scale=0.45)
    add(back_c)

    # ---- valance between the pillars
    if val_h > 0:
        xa, xb = x0 + pw, x1 - pw
        half = (xb - xa) / 2
        y_low = yt - val_h
        n_pts = 64
        xs = [xa + (xb - xa) * i / n_pts for i in range(n_pts + 1)]
        if p.valance == "arch":
            rise = val_h * 0.65
            edge = [(x, y_low + rise * math.sqrt(max(0.0, 1 - ((x - cx) / half) ** 2))) for x in xs]
        elif p.valance == "scalloped":
            n = max(3, round((xb - xa) / max(val_h * 1.2, 1)) | 1)
            rw = (xb - xa) / (2 * n)
            depth = min(val_h * 0.45, rw)
            edge = []
            for x in xs:
                k = min(int((x - xa) / (2 * rw)), n - 1)
                c = xa + rw * (2 * k + 1)
                edge.append((x, y_low + depth * math.sqrt(max(0.0, 1 - ((x - c) / rw) ** 2))))
        else:
            edge = [(xa, y_low), (xb, y_low)]
        outline = Polygon([(xa, yt), (xb, yt), *reversed(edge)])
        val = Component("valance", "Valance", "valance", PartLabel.ornament, "front", outline, z_mm=0, depth_mm=T, group="front_frame")
        if len(edge) > 2:  # decorative groove following the lower edge
            groove = LineString([(x, yy + 2 * bar) for x, yy in edge]).buffer(1.5, cap_style=2).intersection(outline.buffer(-bar))
            val.carving += polygons(groove)
        if p.valance_motif != Motif.none:
            if p.valance == "arch":  # mirrored pair in the spandrels
                s = val_h * 0.6
                left = place(p.valance_motif, xa + half * 0.22, yt - val_h * 0.42, s * 1.3, s)
                right = [affinity.scale(g, -1, 1, origin=(cx, 0)) for g in left]
                shapes = [g for g in left + right if outline.buffer(-bar).contains(g)]
            else:
                shapes = place(p.valance_motif, cx, yt - val_h * 0.45, val_h * 0.9, val_h * 0.55)
            val.holes += bridge(shapes, BRIDGE_MM)
        add(val)

    # ---- canopy
    y = yt
    if p.canopy_mm > 0:
        co = p.canopy_overhang_mm
        add(Component("canopy", "Canopy", "canopy", PartLabel.crown, "front", box(e - co, y, W - e + co, y + p.canopy_mm),
                      z_mm=co, depth_mm=D + co))
        y += p.canopy_mm

    # ---- crown tiers, stepping in
    th, step = p.tier_mm, p.tier_step_mm
    for k in range(p.crown_tiers):
        tx0, tx1 = x0 + k * step, x1 - k * step
        ty0 = y + k * th
        tier = Component(f"tier_{k + 1}", f"Crown tier {k + 1}", "tier", PartLabel.crown, "front", box(tx0, ty0, tx1, ty0 + th),
                         z_mm=-k * step, depth_mm=max(T, D - 2 * k * step))
        mm = max(bar, th * 0.14)
        inner = box(tx0 + mm, ty0 + mm, tx1 - mm, ty0 + th - mm)
        shapes: List[Polygon] = []
        keep_out = []
        if p.tier.motif != Motif.none:
            r = (th - 2 * mm) / 2
            keep_out.append(Point(cx, ty0 + th / 2).buffer(r + bar * 0.5, 48))
            shapes += place(p.tier.motif, cx, ty0 + th / 2, r * 1.5, r * 1.5)
            if k == 0 and p.tier.motif == Motif.om:  # swastikas at both ends of the lowest tier
                for sx in (tx0 + mm + r, tx1 - mm - r):
                    keep_out.append(box(sx - r - bar * 0.5, ty0, sx + r + bar * 0.5, ty0 + th))
                    shapes += place(Motif.swastika, sx, ty0 + th / 2, r * 1.5, r * 1.5)
        cols = max(1, round(p.tier.cols * (tx1 - tx0) / (x1 - x0)))
        ko = unary_union(keep_out) if keep_out else None
        if p.tier.pattern == Pattern.lattice and p.tier.lattice is not None:
            shapes += tiled_lattice(inner, p.tier.lattice, p.tier.web_mm or bar, ko)
        elif p.tier.pattern == Pattern.grid:
            shapes += grid(inner, cols, p.tier.rows, bar, ko)
        elif p.tier.pattern != Pattern.plain:
            shapes += [s for s in fill_panel(inner, p.tier.model_copy(update={"motif": Motif.none, "cols": cols}), bar)
                       if ko is None or not s.intersects(ko)]
        if p.tier.cut:
            tier.holes += bridge(shapes, BRIDGE_MM)
        else:
            tier.carving += shapes
        add(tier)
        if p.finials:
            fw = min(max(step * 0.8, th * 0.3), th * 0.5)
            fx = tx0 + max(step / 2, fw / 2)
            fin = Component(f"finial_l{k + 1}", f"Finial {k + 1} left", "finial", PartLabel.ornament, "front",
                            _finial(fx, ty0 + th, fw, th * 0.8), z_mm=-(k + 0.5) * step + fw / 2, depth_mm=fw)
            add(fin)
            mirror_of(fin, f"finial_r{k + 1}", f"Finial {k + 1} right")
        dims.append(Dimension((tx1, ty0), (tx1, ty0 + th), 80 + k * step, True))

    # ---- shikhar with kalash on top
    ys = y + p.crown_tiers * th
    if p.shikhar != "none" and p.shikhar_mm > 0:
        sw = max(60.0, (x1 - x0) - 2 * step * max(p.crown_tiers, 1))
        sx0 = cx - sw / 2
        kal_h = p.shikhar_mm * 0.3
        sh = p.shikhar_mm - kal_h
        if p.shikhar == "pyramid":
            outline = Polygon([(sx0, ys), (sx0 + sw, ys), (cx + sw * 0.07, ys + sh), (cx - sw * 0.07, ys + sh)])
        elif p.shikhar == "crest":
            # Arched pediment: a raised centre lobe for the medallion between two lower scrolled shoulders.
            sw = (x1 - x0) * 0.92
            sx0 = cx - sw / 2
            def top(u: float) -> float:
                lobe = math.sqrt(max(0.0, 1 - (u / 0.4) ** 2))
                shoulder = 0.55 * math.exp(-(((abs(u) - 0.72) / 0.17) ** 2))
                return max(lobe, shoulder, 0.18)
            us = [-1 + 2 * i / 96 for i in range(97)]
            outline = Polygon([(sx0, ys), *[(cx + u * sw / 2, ys + sh * top(u)) for u in us], (sx0 + sw, ys)])
        else:
            pts = [(cx + sw / 2 * math.cos(a), ys + sh * math.sin(a)) for a in [math.pi * i / 48 for i in range(49)]]
            outline = Polygon(pts)
        depth = max(T, D - 2 * p.crown_tiers * step)
        shik = Component("shikhar", "Shikhar", "shikhar", PartLabel.crown, "front", outline,
                         z_mm=-p.crown_tiers * step, depth_mm=depth)
        for f in (0.25, 0.5, 0.75):  # horizontal grooves
            band = box(sx0, ys + sh * f, sx0 + sw, ys + sh * f + 3).intersection(outline.buffer(-bar))
            shik.carving += polygons(band)
        mot = p.tier.motif if p.tier.motif != Motif.none else Motif.om
        if p.shikhar == "crest":
            r = min(sh * 0.3, sw * 0.12)
            shik.carving += polygons(Point(cx, ys + sh * 0.55).buffer(r + 2 * bar, 48).exterior.buffer(1.5))  # medallion ring
            shapes = place(mot, cx, ys + sh * 0.55, r * 1.4, r * 1.4)
        else:
            shapes = place(mot, cx, ys + sh * 0.36, sw * 0.28, sh * 0.32)
        if all(outline.buffer(-bar).contains(s) for s in shapes):
            (shik.holes.extend(bridge(shapes, BRIDGE_MM)) if p.tier.cut else shik.carving.extend(shapes))
        add(shik)
        kal = _solid(place(Motif.kalash, cx, ys + sh + kal_h / 2, kal_h * 0.9, kal_h), close=max(3.0, kal_h * 0.03))
        if not kal.is_empty:
            add(Component("kalash", "Kalash finial", "kalash", PartLabel.ornament, "front", kal,
                          z_mm=-p.crown_tiers * step - depth / 2 + kal_h * 0.45, depth_mm=kal_h * 0.9))

    # ---- side panels / doors, drawn flat beside the elevation
    if p.side_panels != "none" and p.side_width_mm > 0 and p.side_height_mm > 0:
        sw, sh = p.side_width_mm, p.side_height_mm
        gap = max(150.0, 0.08 * W)
        fx0 = -gap - sw
        is_door = p.side_panels == "doors"
        if is_door:  # hinged on the carcass front edge, swung open towards the viewer
            hinge, open_deg = x0, 110.0
        else:  # fixed walls stand behind the pillars and run back to the (possibly narrower) back panel
            hinge = x0 + pw  # just behind the pillars, enclosing any side bays
            open_deg = -math.degrees(math.acos(min(1.0, inset / sw)))
        panel = Component(
            "side_l", "Left door" if is_door else "Left side panel", "door" if is_door else "side", PartLabel.door, "flat",
            box(fx0, yb, fx0 + sw, yb + sh), closed_dx=hinge - fx0, hinge_x=hinge, open_deg=open_deg,
        )
        fm = max(2 * bar, 0.07 * sw)
        _fill(panel, box(fx0 + fm, yb + fm, fx0 + sw - fm, yb + sh - fm), p.side, bar, motif_scale=0.55,
              board=box(fx0 + 2.5 * (p.side.web_mm or bar), yb + 2.5 * (p.side.web_mm or bar),
                        fx0 + sw - 2.5 * (p.side.web_mm or bar), yb + sh - 2.5 * (p.side.web_mm or bar)))
        add(panel)
        mirror_of(panel, "side_r", "Right door" if is_door else "Right side panel")
        dims.append(Dimension((fx0, yb + sh), (fx0 + sw, yb + sh), 60, False))
        dims.append(Dimension((fx0, yb), (fx0, yb + sh), -60, True))

    # ---- overall dimensions
    top = max(c.outline.bounds[3] for c in comps if c.view == "front")
    dims.append(Dimension((0, 0), (W, 0), -90, False))
    beyond = max(c.outline.bounds[2] for c in comps) - W  # flat side panels sit to the right
    dims.append(Dimension((W, 0), (W, top), max(0.0, beyond) + 80 + 0.06 * max(W, top), True))
    if p.base_mm > 0:
        dims.append(Dimension((W, p.plinth_mm), (W, p.plinth_mm + p.base_mm), 80, True))
    if p.plinth_mm > 0:
        dims.append(Dimension((W, 0), (W, p.plinth_mm), 80, True))
    dims.append(Dimension((W, yb), (W, yt), 80, True))
    return Design(p, comps, dims)
