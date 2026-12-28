"""Toolpaths and G-code for the nested sheets (2.5D routing, no external CAM needed).

Per sheet, run in this order (one file per tool, so routers without a tool changer just swap bits):
  1. carving bit:  pockets for surface carving (CARVING layer), cleared with concentric offsets
  2. profile bit:  inside profiles for jaali apertures (JAALI_VECTORS), full depth
                   outside profiles for the parts (CUT_LINES), full depth, holding tabs on the last passes
Zero: X0 Y0 = front-left corner of the sheet, Z0 = top of the material. Units mm.
"""
import io
import math
import zipfile
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import substring

from ..schemas import (
    Artifact, CamOperation, CamRequest, CamResult, CamSheet, MachineSettings, NestedSheet, NestingRequest, ToolpathPreview,
)
from .geometry import _polygons

RAPID_MM_PER_MIN = 5000.0  # for time estimates only
SIMPLIFY_MM = 0.02
Pt = Tuple[float, float]


@dataclass
class Path:
    ring: List[Pt]  # closed: first point repeated at the end
    depths: List[float]  # negative Z per pass, shallow to deep
    tabs: List[Tuple[float, float]] = field(default_factory=list)  # (start, end) distances along the ring
    tab_z: float = 0.0
    stay_down: bool = False  # connect from the previous path at depth (inside an already-cleared pocket)


@dataclass
class Op:
    name: str
    kind: str
    tool: str
    tool_diameter: float
    feed: float
    depth: float
    paths: List[Path]


def _depths(total: float, per_pass: float) -> List[float]:
    n = max(1, math.ceil(total / per_pass - 1e-9))
    return [-round(total * (k + 1) / n, 3) for k in range(n)]


def _ring(poly: Polygon, ccw: bool) -> List[Pt]:
    p = orient(poly.simplify(SIMPLIFY_MM, preserve_topology=True), 1.0 if ccw else -1.0)
    return [(float(x), float(y)) for x, y in p.exterior.coords]


def _valid(points) -> Optional[Polygon]:
    if len(points) < 3:
        return None
    poly = Polygon(points)
    if not poly.is_valid:
        parts = _polygons(poly.buffer(0))
        poly = max(parts, key=lambda q: q.area) if parts else None
    return poly if poly is not None and poly.area > 0 else None


def _offset(poly: Polygon, d: float) -> List[Polygon]:
    return [p for p in _polygons(poly.buffer(d, join_style=1, quad_segs=8)) if p.area > 1e-6]


def _tabs(ring: List[Pt], m: MachineSettings, tool: float) -> List[Tuple[float, float]]:
    length = LineString(ring).length
    span = m.tab_width_mm + tool  # the cutter centre lifts this long to leave tab_width of material
    n = int(min(8, max(2, round(length / 500))))
    if length < n * span * 2.5:
        return []
    return [((k + 0.5) * length / n - span / 2, (k + 0.5) * length / n + span / 2) for k in range(n)]


def _nearest_first(items: list, start: Pt, key: Callable[[object], Pt]) -> list:
    """Greedy nearest-neighbour order to keep rapids short."""
    rest, out, cur = list(items), [], start
    while rest:
        i = min(range(len(rest)), key=lambda j: (key(rest[j])[0] - cur[0]) ** 2 + (key(rest[j])[1] - cur[1]) ** 2)
        item = rest.pop(i)
        out.append(item)
        cur = key(item)
    return out


def plan_sheet(sheet: NestedSheet, req: NestingRequest, m: MachineSettings) -> Tuple[List[Op], List[str]]:
    """Toolpaths for one nested sheet. Returns the operations (in run order) and warnings."""
    tool, carve_tool = req.tool_diameter_mm, m.carve_tool_diameter_mm
    r, rc = tool / 2, carve_tool / 2
    conventional = m.direction == "conventional"
    through = sheet.thickness_mm + m.breakthrough_mm
    tab_z = -(sheet.thickness_mm - m.tab_height_mm) if m.tab_height_mm < sheet.thickness_mm else 0.0
    profile_depths = _depths(through, req.pass_depth_mm)
    carve_depths = _depths(min(m.carve_depth_mm, sheet.thickness_mm - 1), req.pass_depth_mm)
    warnings: List[str] = []
    skipped_holes = skipped_carving = 0

    inside, outside, pockets = [], [], []
    pieces = _nearest_first(sheet.pieces, (0.0, 0.0), lambda p: (min(x for x, _ in p.outline_mm), min(y for _, y in p.outline_mm)))
    for piece in pieces:
        outline = _valid(piece.outline_mm)
        if outline is None:
            warnings.append(f"{piece.name}: outline is not a valid closed shape and was skipped.")
            continue
        holes = [h for h in (_valid(h) for h in piece.holes_mm) if h is not None]
        holes += [Polygon(i) for i in outline.interiors]

        # Pockets: concentric rings from the outside in, staying down while inside the pocket.
        for c in piece.carving_mm:
            poly = _valid(c)
            if poly is None:
                continue
            first = _offset(poly, -rc) or _offset(poly, -rc / 2)  # very thin grooves: cut on the spine (≤ rc/2 overcut)
            if not first:
                skipped_carving += 1
                continue
            for region in first:
                rings, level, d = [], [region], 0.0
                while level:
                    rings += [_ring(p, ccw=not conventional) for p in level]
                    d += m.carve_stepover * carve_tool
                    level = _offset(region, -d)
                for k, ring in enumerate(rings):
                    stay = k > 0 and LineString([rings[k - 1][-1], ring[0]]).within(region.buffer(0.01))
                    pockets.append(Path(ring, carve_depths, stay_down=stay))

        # Inside profiles (apertures): cutter inside the hole.
        hole_paths = []
        for h in holes:
            shrunk = _offset(h, -r)
            if not shrunk:
                skipped_holes += 1
                continue
            hole_paths += [Path(_ring(p, ccw=conventional), profile_depths) for p in shrunk]
        inside += _nearest_first(hole_paths, (outline.bounds[0], outline.bounds[1]), lambda p: p.ring[0])

        # Outside profile: cutter outside the part, tabs keep it attached on the final passes.
        for p in _offset(Polygon(outline.exterior), r):
            ring = _ring(p, ccw=not conventional)
            outside.append(Path(ring, profile_depths, _tabs(ring, m, tool) if m.tabs and tab_z < 0 else [], tab_z))

    if skipped_holes:
        warnings.append(
            f"Sheet {sheet.index}: {skipped_holes} jaali apertures are narrower than the {tool:g} mm cutter and were not cut; "
            "use a smaller bit or a V-carve toolpath for them."
        )
    if skipped_carving:
        warnings.append(
            f"Sheet {sheet.index}: {skipped_carving} carving details are narrower than the {carve_tool:g} mm carving bit and were "
            "skipped; use a V-bit (V-carve in Aspire / ArtCAM) for fine detail."
        )

    t1 = f"T1 {tool:g} mm end mill"
    t2 = f"T2 {carve_tool:g} mm carving bit"
    ops = []
    if pockets:
        ops.append(Op("Carving pockets", "pocket", t2, carve_tool, req.carve_feed_mm_per_min, -carve_depths[-1], pockets))
    if inside:
        ops.append(Op("Jaali - inside profile", "inside", t1, tool, req.feed_rate_mm_per_min, through, inside))
    if outside:
        ops.append(Op("Parts - outside profile with tabs" if m.tabs else "Parts - outside profile", "outside", t1, tool,
                      req.feed_rate_mm_per_min, through, outside))
    return ops, warnings


# ------------------------------------------------------------------ G-code

class _Writer:
    def __init__(self, m: MachineSettings):
        self.m = m
        self.lines: List[str] = []
        self.pos: Pt = (0.0, 0.0)
        self.z = m.safe_z_mm
        self.cut = self.rapid = self.plunge = 0.0
        self._feed: Optional[float] = None

    def emit(self, s: str) -> None:
        self.lines.append(s)

    def _f(self, feed: float) -> str:
        if feed == self._feed:
            return ""
        self._feed = feed
        return f" F{feed:.0f}"

    def retract(self) -> None:
        if self.z < self.m.safe_z_mm:
            self.emit(f"G0 Z{self.m.safe_z_mm:.3f}")
            self.rapid += self.m.safe_z_mm - self.z
            self.z = self.m.safe_z_mm

    def rapid_to(self, p: Pt) -> None:
        self.retract()
        self.rapid += math.dist(self.pos, p)
        self.emit(f"G0 X{p[0]:.3f} Y{p[1]:.3f}")
        self.pos = p

    def z_to(self, z: float) -> None:
        if abs(z - self.z) < 1e-6:
            return
        if z < self.z:
            if self.z > 1.0:  # rapid down to just above the surface first
                self.emit("G0 Z1.000")
                self.rapid += self.z - 1.0
                self.z = 1.0
            self.plunge += self.z - z
        self.emit(f"G1 Z{z:.3f}{self._f(self.m.plunge_feed_mm_per_min)}")
        self.z = z

    def line_to(self, p: Pt, feed: float) -> None:
        self.cut += math.dist(self.pos, p)
        self.emit(f"G1 X{p[0]:.3f} Y{p[1]:.3f}{self._f(feed)}")
        self.pos = p

    def path(self, path: Path, feed: float) -> None:
        if path.stay_down and self.z < 0:
            self.line_to(path.ring[0], feed)
        else:
            self.rapid_to(path.ring[0])
        for depth in path.depths:
            self.z_to(depth)
            tabbed = path.tabs and depth < path.tab_z
            if not tabbed:
                for p in path.ring[1:]:
                    self.line_to(p, feed)
                continue
            line = LineString(path.ring)
            edges = [0.0] + [v for t in path.tabs for v in t] + [line.length]
            for k in range(len(edges) - 1):
                seg = substring(line, edges[k], edges[k + 1])
                in_tab = k % 2 == 1
                self.z_to(path.tab_z if in_tab else depth)
                for p in list(seg.coords)[1:]:
                    self.line_to((float(p[0]), float(p[1])), feed)
            self.z_to(depth)
        # The next path either connects inside the pocket or retracts on its rapid move.


def write_gcode(sheet: NestedSheet, op: Op, m: MachineSettings, job_label: str) -> Tuple[str, float]:
    """One operation as a standalone program. Returns (text, estimated minutes)."""
    w = _Writer(m)
    w.emit(f"({job_label} - sheet {sheet.index} - {sheet.material_name} {sheet.thickness_mm:g} mm)")
    w.emit(f"({op.name} - {op.tool} - depth {op.depth:.2f} mm - {len(op.paths)} paths)")
    w.emit(f"(Zero: X0 Y0 front-left corner of the {sheet.width_mm:g} x {sheet.height_mm:g} mm sheet, Z0 top of material)")
    w.emit("G21 G90 G17 G94")
    w.emit(f"G0 Z{m.safe_z_mm:.3f}")
    w.emit(f"M3 S{m.spindle_rpm}")
    for path in op.paths:
        w.path(path, op.feed)
    w.retract()
    w.emit("M5")
    w.emit("G0 X0.000 Y0.000")
    w.emit("M30")
    minutes = w.cut / op.feed + w.plunge / m.plunge_feed_mm_per_min + w.rapid / RAPID_MM_PER_MIN
    text = "\n".join(w.lines).encode("ascii", "replace").decode() + "\n"
    if m.post == "mach3":
        text = "%\n" + text + "%\n"
    return text, minutes


def _setup_sheet(result_sheets: Sequence[CamSheet], req: CamRequest, warnings: Sequence[str]) -> str:
    m, n = req.machine, req.nesting
    lines = [
        "MANDIR STUDIO - CNC SETUP SHEET",
        "",
        "Zero:   X0 Y0 = front-left corner of the sheet; Z0 = TOP of the material (touch off on each sheet).",
        f"Tools:  T1 {n.tool_diameter_mm:g} mm flat end mill (profiles)   T2 {m.carve_tool_diameter_mm:g} mm bit (carving pockets)",
        f"Feeds:  cut {n.feed_rate_mm_per_min:g} mm/min, carve {n.carve_feed_mm_per_min:g} mm/min, plunge {m.plunge_feed_mm_per_min:g} mm/min, "
        f"{n.pass_depth_mm:g} mm per pass, spindle {m.spindle_rpm} rpm",
        f"Cuts go {m.breakthrough_mm:g} mm into the spoilboard. "
        + (f"Tabs {m.tab_width_mm:g} x {m.tab_height_mm:g} mm hold the parts; cut them with a flush-trim / chisel." if m.tabs else "No tabs: clamp or vacuum-hold the parts."),
        "",
        "Run the files of each sheet in their numbered order (carving before cutting, inside before outside).",
        "",
    ]
    for s in result_sheets:
        lines.append(f"SHEET {s.index}: {s.material_name} {s.thickness_mm:g} mm  (~{s.minutes:.0f} min)")
        for op in s.operations:
            lines.append(f"   {op.file:44s} {op.name}; {op.tool}; {op.passes} pass(es) to {op.depth_mm:.1f} mm; ~{op.minutes:.0f} min")
        lines.append("")
    if warnings:
        lines += ["NOTES"] + [f" - {w}" for w in warnings] + [""]
    lines += [
        "PREFER YOUR OWN CAM (Vectric Aspire / ArtCAM)? Import nested_sheets.dxf instead and assign:",
        "   CUT_LINES      -> 2D Profile, Outside, full depth + tabs",
        "   JAALI_VECTORS  -> 2D Profile, Inside, full depth (or V-Carve for apertures smaller than the cutter)",
        "   CARVING        -> V-Carve / Pocket, shallow",
    ]
    return "\n".join(lines) + "\n"


def generate_cam(
    sheets: Sequence[NestedSheet], req: CamRequest, revision: int, out_path, artifact_url: Callable[[str], str], job_label: str = "Mandir Studio"
) -> CamResult:
    m = req.machine
    ext = "tap" if m.post == "mach3" else "nc"
    warnings: List[str] = []
    result_sheets: List[CamSheet] = []
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for sheet in sheets:
            ops, warn = plan_sheet(sheet, req.nesting, m)
            warnings += warn
            cam_ops, previews, total = [], [], 0.0
            for k, op in enumerate(ops, start=1):
                tool_tag = op.tool.split()[0]
                name = f"sheet{sheet.index:02d}_{k}_{op.kind}_{tool_tag}_{op.tool_diameter:g}mm.{ext}"
                text, minutes = write_gcode(sheet, op, m, job_label)
                zf.writestr(name, text)
                total += minutes
                length = sum(LineString(p.ring).length * len(p.depths) for p in op.paths)
                cam_ops.append(CamOperation(
                    name=op.name, kind=op.kind, tool=op.tool, depth_mm=round(op.depth, 2), passes=max(len(p.depths) for p in op.paths),
                    paths=len(op.paths), length_m=round(length / 1000, 2), minutes=round(minutes, 1), file=name,
                ))
                previews += [ToolpathPreview(kind=op.kind, points=[(round(x, 1), round(y, 1)) for x, y in p.ring]) for p in op.paths]
            result_sheets.append(CamSheet(
                index=sheet.index, material_name=sheet.material_name, thickness_mm=sheet.thickness_mm,
                operations=cam_ops, minutes=round(total, 1), toolpaths=previews,
            ))
        zf.writestr("SETUP.txt", _setup_sheet(result_sheets, req, warnings))
    out_path.write_bytes(buf.getvalue())
    return CamResult(
        revision=revision, post=m.post, sheets=result_sheets, minutes=round(sum(s.minutes for s in result_sheets), 1),
        warnings=warnings,
        artifact=Artifact(name=out_path.name, media_type="application/zip", url=artifact_url(out_path.name)),
    )

