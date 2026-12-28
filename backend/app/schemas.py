from datetime import datetime
from enum import Enum
from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator


class MandirParameters(BaseModel):
    width_mm: float = Field(900.0, gt=0, le=5000)
    height_mm: float = Field(1200.0, gt=0, le=5000)
    depth_mm: float = Field(450.0, gt=0, le=5000)
    material_thickness: float = Field(25.0, gt=0, le=200)

    @model_validator(mode="after")
    def _check_proportions(self) -> "MandirParameters":
        t = self.material_thickness
        if 2 * t >= self.width_mm:
            raise ValueError("material_thickness must be less than half of width_mm")
        if 2 * t >= self.height_mm:
            raise ValueError("material_thickness must be less than half of height_mm")
        if t >= self.depth_mm:
            raise ValueError("material_thickness must be less than depth_mm")
        return self


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"


class BBoxMM(BaseModel):
    min_x: float
    min_y: float
    max_x: float
    max_y: float


class PartLabel(str, Enum):
    crown = "crown"
    pillar = "pillar"
    shelf = "shelf"
    counter_top = "counter_top"
    drawer_front = "drawer_front"
    back_panel = "back_panel"
    jaali_insert = "jaali_insert"
    panel = "panel"
    valance = "valance"  # arch, valance or frame band across the front
    scroll = "scroll"  # carved floral scrollwork panel
    border = "border"  # narrow inlaid border strip
    ornament = "ornament"  # separate decorative cut piece (peacock, elephant, kalash)
    door = "door"  # door / side panel, hinged at the carcass edge (drawn flat on the design sheet)
    opening = "opening"


class PartShape(str, Enum):
    auto = "auto"
    rectangle = "rectangle"
    ellipse = "ellipse"
    freeform = "freeform"
    curved = "curved"  # corner-preserving: straight runs, true arcs and smooth free curves
    custom = "custom"  # outline adjusted by hand in the editor; used verbatim


class DetectedPart(BaseModel):
    """A part on the source photo. polygon_px is the raw traced outline (source-image pixels)."""

    id: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9_-]+$")
    label: PartLabel
    source: Literal["auto", "user"] = "auto"
    shape: PartShape = PartShape.auto
    polygon_px: List[Tuple[float, float]] = Field(min_length=3, max_length=2000)
    traced_px: Optional[List[Tuple[float, float]]] = Field(
        None, max_length=2000, description="Original detected outline, kept when the part is adjusted by hand"
    )
    members: Optional[List["DetectedPart"]] = Field(
        None, max_length=20, description="Parts this one was grouped from; ungrouping restores them"
    )


class EditablePart(DetectedPart):
    outline_px: List[Tuple[float, float]] = Field(description="Regularized outline that will be cut, in pixels")
    fitted_shape: Literal["rectangle", "ellipse", "freeform", "curved"]


class DetectedPartSummary(EditablePart):
    cut: bool = Field(description="False for labels that are not cut (e.g. 'opening')")
    area_mm2: float
    bbox_mm: BBoxMM
    jaali_paths: int


class PartsUpdate(BaseModel):
    parts: List[DetectedPart] = Field(max_length=500)
    frame_px: Optional[Tuple[float, float, float, float]] = Field(
        None, description="Mandir frame (x0, y0, x1, y1) on the source image that the entered width × height refer to"
    )
    parameters: Optional[MandirParameters] = Field(None, description="Corrected overall size / board thickness")
    sync_design: bool = Field(False, description="Also update the parametric design's pillar widths and drawer / shelf counts from these parts")

    @field_validator("parts")
    @classmethod
    def _unique_ids(cls, parts: List[DetectedPart]) -> List[DetectedPart]:
        if len({p.id for p in parts}) != len(parts):
            raise ValueError("part ids must be unique")
        return parts


class MergeRequest(BaseModel):
    parts: List[DetectedPart] = Field(min_length=2, max_length=20)


class SplitRequest(BaseModel):
    part: DetectedPart
    line_px: List[Tuple[float, float]] = Field(min_length=2, max_length=500, description="Cut line drawn across the part")


class OutlineRequest(BaseModel):
    part: DetectedPart


class PointPrompt(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)


class SourceImage(BaseModel):
    url: str
    width: int
    height: int


class PartSummary(BaseModel):
    name: str
    kind: str
    width_mm: float
    height_mm: float


class Artifact(BaseModel):
    name: str
    media_type: str
    url: str


class Calibration(BaseModel):
    subject_bbox_px: List[int]
    mm_per_px_x: float
    mm_per_px_y: float


class IgnoredPart(BaseModel):
    """Something the parser traced but left out of the design, with why, so it can be checked against the photo."""

    polygon_px: List[Tuple[float, float]]
    reason: str


class JobResult(BaseModel):
    revision: int
    parameters: MandirParameters
    calibration: Calibration
    image: SourceImage
    detected_parts: List[DetectedPartSummary]
    cut_parts: List[PartSummary]
    jaali_detected: int
    jaali_exported: int = Field(description="Cut-through jaali paths (inside jaali inserts)")
    carving_exported: int = Field(0, description="Surface motif paths for V-carving / engraving")
    artifacts: List[Artifact]
    photos: List[Artifact] = Field([], description="Uploaded photos as used (stitched front, side, details)")
    depth_estimate_mm: Optional[float] = Field(None, description="Depth suggested by the side photo")
    silhouette_px: Optional[List[Tuple[float, float]]] = Field(None, description="Mandir outline (background removed)")
    ignored_parts: List[IgnoredPart] = Field([], description="Traced shapes left out of the design, each with the reason")
    source: Literal["design", "trace"] = Field(
        "trace", description="What the 3D model, cut list and nesting come from: the parametric design or traced parts"
    )
    warnings: List[str] = []


class Pattern(str, Enum):
    plain = "plain"
    grid = "grid"          # square lattice
    diamond = "diamond"    # diagonal lattice
    flower = "flower"      # four-petal floral lattice
    mandala = "mandala"    # rings of lotus petals around a central medallion
    traced = "traced"      # the board's own apertures, traced from the photo
    lattice = "lattice"    # a regular repeat measured from the photo (pitch + unit cell), tiled exactly


class Motif(str, Enum):
    none = "none"
    om = "om"
    swastika = "swastika"
    ganesha = "ganesha"
    peacock = "peacock"
    kalash = "kalash"
    lotus = "lotus"
    bell = "bell"


class LatticeSpec(BaseModel):
    """A periodic jaali measured from the photo: two repeat vectors (mm, y up) and one unit cell's apertures in
    lattice coordinates (u, v in 0..1). Tiled centred on each board, so the pattern stays symmetric."""

    v1_mm: Tuple[float, float]
    v2_mm: Tuple[float, float]
    holes: List[List[Tuple[float, float]]] = Field(max_length=8)


class PanelDesign(BaseModel):
    pattern: Pattern = Pattern.plain
    motif: Motif = Motif.none
    cols: int = Field(3, ge=1, le=16, description="Lattice cells across")
    rows: int = Field(5, ge=1, le=30, description="Lattice cells down")
    cut: bool = Field(True, description="Cut through (backlit jaali); otherwise V-carved on the surface")
    traced: Optional[List[List[Tuple[float, float]]]] = Field(
        None, max_length=3000, description="pattern 'traced': aperture outlines, board-normalised (0..1, y up)"
    )
    lattice: Optional[LatticeSpec] = Field(None, description="pattern 'lattice': the measured repeat")
    web_mm: Optional[float] = Field(None, ge=2, le=50, description="Bar width between apertures (traced patterns: measured)")
    medallion: Optional[Tuple[float, float, float]] = Field(
        None, description="Solid medallion (cx, cy, r) board-normalised (r relative to the board's shorter side); the motif sits in it"
    )


class DepthOverride(BaseModel):
    """A board's own placement in depth, set by hand or accepted from the estimate. Either field may be left unset."""

    z_mm: Optional[float] = Field(None, ge=-2000, le=500, description="Front face: 0 = the front plane, negative = set back from it")
    depth_mm: Optional[float] = Field(None, gt=0, le=800, description="Extrusion thickness (the board thickness when unset)")


class DesignParams(BaseModel):
    """Parametric mandir: every board is generated from these numbers, mirror-symmetric by construction.

    Heights stack bottom-up: plinth, drawer base, counter, body (pillars, back panel, valance), canopy,
    crown tiers, shikhar. width_mm is the widest point (counter / canopy), excluding side panels.
    """

    style: Literal["open_shrine", "cabinet", "wall_unit"] = "open_shrine"
    finish: Literal["teak", "sheesham", "rosewood", "walnut", "marble"] = Field("teak", description="Look in the 3D preview")
    width_mm: float = Field(1500, gt=100, le=5000)
    height_mm: float = Field(2057, gt=100, le=5000)
    depth_mm: float = Field(450, gt=50, le=3000)
    thickness_mm: float = Field(18, gt=2, le=100)

    plinth_mm: float = Field(100, ge=0, le=1000)
    base_mm: float = Field(200, ge=0, le=2000, description="Drawer base height (0 = no base)")
    drawers_across: int = Field(3, ge=0, le=8)
    drawers_down: int = Field(1, ge=1, le=6)
    counter_overhang_mm: float = Field(20, ge=0, le=300)

    pillar_mm: float = Field(76, ge=0, le=1000, description="Pillar / side wall width (0 = none)")
    pillar_motif: Motif = Motif.om
    bay_mm: float = Field(0, ge=0, le=2000, description="Side bay width between pillar and back panel (0 = none)")
    mullion_mm: float = Field(0, ge=0, le=500, description="Inner pillar between each side bay and the back panel (0 = none)")
    back_inset_mm: float = Field(
        0, ge=0, le=1000, description="Back panel narrower by this much per side; fixed side panels splay in from the pillars to it"
    )
    shelves: int = Field(0, ge=0, le=10, description="Shelves in each side bay")
    back: PanelDesign = PanelDesign(pattern=Pattern.mandala, motif=Motif.om)
    back_top_motif: Motif = Field(Motif.none, description="Small motif row above the back panel's centre (e.g. bells)")
    back_library_id: Optional[str] = Field(None, description="Design library panel to cut into the back panel (replaces the pattern)")
    depth_overrides: Dict[str, DepthOverride] = Field({}, description="Per-board depth placement, keyed by board key (see DesignState.boards)")

    valance: Literal["none", "straight", "arch", "scalloped"] = "arch"
    valance_mm: float = Field(250, ge=0, le=1500)
    valance_motif: Motif = Motif.none

    canopy_mm: float = Field(0, ge=0, le=500, description="Top slab / cornice thickness (0 = none)")
    canopy_overhang_mm: float = Field(0, ge=0, le=300)
    crown_tiers: int = Field(3, ge=0, le=6)
    tier_mm: float = Field(100, ge=10, le=1000)
    tier_step_mm: float = Field(40, ge=0, le=500, description="Each tier steps in by this much per side")
    tier: PanelDesign = PanelDesign(pattern=Pattern.grid, motif=Motif.om, cols=12, rows=1)
    shikhar: Literal["none", "pyramid", "dome", "crest"] = "pyramid"  # crest: arched pediment with a centre medallion
    shikhar_mm: float = Field(250, ge=0, le=2000)
    finials: bool = True

    side_panels: Literal["none", "doors", "fixed"] = "fixed"
    side_width_mm: float = Field(610, ge=0, le=3000)
    side_height_mm: float = Field(1168, ge=0, le=5000)
    side: PanelDesign = PanelDesign(pattern=Pattern.grid, motif=Motif.ganesha, cols=3, rows=5)

    @model_validator(mode="after")
    def _fits(self) -> "DesignParams":
        if self.body_height_mm < 100:
            raise ValueError(
                f"the stacked heights leave only {self.body_height_mm:.0f} mm for the body; "
                "reduce plinth, base, valance, canopy, crown or shikhar heights, or increase height_mm"
            )
        inner = self.width_mm - 2 * (self.edge_mm + self.pillar_mm + self.bay_mm + self.mullion_mm + self.back_inset_mm)
        if inner < 100:
            raise ValueError("pillars, side bays, inner pillars and the back inset leave less than 100 mm for the back panel; reduce them")
        if self.side_panels == "fixed" and self.back_inset_mm >= self.side_width_mm > 0:
            raise ValueError("the side panels must be wider than the back inset they span")
        top = self.width_mm - 2 * self.edge_mm - 2 * self.tier_step_mm * self.crown_tiers
        if self.crown_tiers and top < 50:
            raise ValueError("the crown tiers step in past the centre; reduce tier_step_mm or crown_tiers")
        return self

    @property
    def edge_mm(self) -> float:
        """Carcass inset from the overall width: the larger of the counter and canopy overhangs."""
        return max(self.counter_overhang_mm if self.base_mm > 0 else 0.0, self.canopy_overhang_mm if self.canopy_mm > 0 else 0.0)

    @property
    def counter_mm(self) -> float:
        return self.thickness_mm if self.base_mm > 0 else 0.0

    @property
    def crown_mm(self) -> float:
        return self.crown_tiers * self.tier_mm

    @property
    def body_height_mm(self) -> float:
        return (
            self.height_mm - self.plinth_mm - self.base_mm - self.counter_mm - self.canopy_mm - self.crown_mm
            - (self.shikhar_mm if self.shikhar != "none" else 0)
        )


class FitEvidence(BaseModel):
    """What the photo analysis found, so the designer can see why each parameter was chosen."""

    name: str
    value: str
    confidence: float = Field(ge=0, le=1)
    source: str = Field(description="e.g. 'depth', 'edges', 'symmetry', 'recognition', 'default'")


class DesignComponent(BaseModel):
    key: str
    name: str
    role: str
    label: PartLabel
    view: Literal["front", "flat"]
    width_mm: float
    height_mm: float
    holes: int
    carving: int


class ReferencePart(BaseModel):
    """Shown for reference only, never cut from sheet: skipped pillars, deity niches, cast add-on figures."""

    name: str
    kind: Literal["pillar", "add_on", "opening"]
    width_mm: float
    height_mm: float
    note: str


class BoardDepth(BaseModel):
    """Where a board stands in depth now, what the photo's depth map suggests, and whether it was set by hand."""

    key: str
    name: str
    role: str
    z_mm: float
    depth_mm: float
    suggested_z_mm: Optional[float] = Field(None, description="Estimated from the depth map (approximate: a monocular estimate)")
    suggestion_confidence: Optional[float] = None
    overridden: bool = False


class ScoreBand(BaseModel):
    name: str
    iou: float = Field(description="Overlap of the design with the photo's silhouette in this horizontal band (0..1)")
    missing: float = Field(description="Share of the photo's silhouette in this band that the design does not cover")
    detail_recall: float = Field(1.0, description="Share of the photo's edges in this band that have a cut or carve line of the design beside them")


class UnusedPart(BaseModel):
    id: str
    label: str
    bbox_px: Tuple[int, int, int, int]
    covered: float = Field(description="Share of this traced part that the design covers (0..1)")


class ScoreReport(BaseModel):
    """How closely the design matches the photo, measured by rendering the design back onto the photo's frame."""

    silhouette_iou: float
    missing_share: float = Field(description="Photo silhouette the design leaves empty")
    extra_share: float = Field(description="Design area where the photo shows nothing")
    bands: List[ScoreBand]
    detail_recall: float = Field(1.0, description="Share of the photo's edges (barbs, scrolls, inlay lines) matched by a design line within a few pixels")
    detail_precision: float = Field(1.0, description="Share of the design's lines that sit on a photo edge")
    part_recall: float = Field(description="Area-weighted share of the traced parts the design actually uses")
    parts_total: int
    unused_parts: List[UnusedPart]
    ignored: Dict[str, int] = Field({}, description="Traced shapes deliberately left out, by reason")
    summary: List[str] = []


class DesignState(BaseModel):
    revision: int
    params: DesignParams
    fitted: Optional[DesignParams] = Field(None, description="Parameters as fitted from the photo, for 'reset'")
    evidence: List[FitEvidence] = []
    components: List[DesignComponent] = []
    reference: List[ReferencePart] = []
    boards: List[BoardDepth] = []
    symmetry: Optional[float] = Field(None, description="How mirror-symmetric the photo is (0..1)")
    sheet_url: str
    overlay_url: Optional[str] = Field(None, description="Photo with the fitted structure drawn over it")
    warnings: List[str] = []


class DesignRecord(BaseModel):
    """Internal: the job's parametric design, persisted next to the detection."""

    revision: int = 1
    params: DesignParams
    fitted: DesignParams
    evidence: List[FitEvidence] = []
    symmetry: Optional[float] = None
    warnings: List[str] = []
    frame_px: Optional[Tuple[float, float, float, float]] = None  # the mandir's frame in photo px (left, top, right, bottom)


class DesignUpdate(BaseModel):
    params: DesignParams


class SourceUpdate(BaseModel):
    source: Literal["design", "trace"]


class ModelPart(BaseModel):
    id: str
    name: str
    label: PartLabel
    outline_mm: List[Tuple[float, float]]
    # Parametric designs carry each board's own apertures / carving and its 3D placement explicitly.
    holes_mm: List[List[Tuple[float, float]]] = []
    carving_mm: List[List[Tuple[float, float]]] = []
    z_mm: Optional[float] = Field(None, description="Front face position (0 = front plane, negative = set back)")
    depth_mm: Optional[float] = Field(None, description="Extrusion depth (board thickness when not set)")
    hinge_x_mm: Optional[float] = Field(None, description="Doors / side panels: vertical hinge line (x)")
    open_deg: Optional[float] = Field(None, description="Doors / side panels: how far they are swung open")


class StructuralPart(BaseModel):
    name: str
    width_mm: float
    height_mm: float


class CutPiece(BaseModel):
    """A flat board as it is cut on the CNC (shelves/counter tops are width x depth, not their front edge)."""

    name: str
    label: str
    width_mm: float
    height_mm: float
    outline_mm: List[Tuple[float, float]]
    holes_mm: List[List[Tuple[float, float]]] = []
    carving_mm: List[List[Tuple[float, float]]] = []


AddOnType = Literal["elephant", "peacock", "pillar_capital", "figure"]


class AddOn(BaseModel):
    """A catalogue cast-resin / 3D-printed module: bought in, never cut from sheet, priced at a fixed casting cost."""

    name: str
    type: AddOnType
    width_mm: float
    height_mm: float


class InlayGroup(BaseModel):
    """Pockets of one colour read from the photo: CNC-pocketed, filled with pigmented resin, sanded flush."""

    name: str = Field(description="Pigment colour, or 'engraved only' for pockets that stay unfilled")
    rgb: Tuple[int, int, int]
    patches: int
    area_mm2: float
    resin: bool


class ModelGeometry(BaseModel):
    """Calibrated geometry for in-browser 2D/3D previews (front elevation: x right, y up, mm)."""

    revision: int
    parameters: MandirParameters
    front_parts: List[ModelPart]
    structural_parts: List[StructuralPart]
    jaali_mm: List[List[Tuple[float, float]]]
    carving_mm: List[List[Tuple[float, float]]] = []
    cut_pieces: List[CutPiece] = []
    orphan_jaali: int = 0
    source: Literal["design", "trace"] = "trace"
    carcass_mm: Optional[Tuple[float, float, float, float]] = Field(
        None, description="Cabinet body extent (x0, y0, x1, y1) for the 3D carcass; None = the whole overall size"
    )
    finish: Optional[str] = Field(None, description="Suggested 3D finish (e.g. 'marble' for a white marble / Corian mandir)")
    addons: List[AddOn] = []
    inlay: List[InlayGroup] = []


class Material(BaseModel):
    id: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(min_length=1, max_length=80)
    thickness_mm: float = Field(gt=0, le=100)
    sheet_width_mm: float = Field(2440, gt=100, le=6000)
    sheet_height_mm: float = Field(1220, gt=100, le=6000)
    sheet_price: float = Field(ge=0)


class NestingRequest(BaseModel):
    # Single-material defaults, used when no material library is supplied.
    sheet_width_mm: float = Field(2440, gt=100, le=6000)
    sheet_height_mm: float = Field(1220, gt=100, le=6000)
    sheet_price: float = Field(4500, ge=0)
    materials: List[Material] = Field([], max_length=30)
    assignments: Dict[str, str] = Field({}, description="Part label (or 'carcass') -> material id")
    overrides: Dict[str, str] = Field({}, description="Cut piece name -> material id")

    tool_diameter_mm: float = Field(6, gt=0, le=50)
    spacing_mm: float = Field(12, ge=0, le=100, description="Gap between parts; must fit the tool path")
    edge_margin_mm: float = Field(10, ge=0, le=200)
    allow_rotation: bool = True
    currency: str = Field("₹", max_length=4)
    cnc_rate_per_hour: float = Field(1200, ge=0)
    feed_rate_mm_per_min: float = Field(3000, gt=0)
    carve_feed_mm_per_min: float = Field(2000, gt=0, description="V-carve / engraving feed (single pass)")
    pass_depth_mm: float = Field(6, gt=0)
    setup_minutes_per_sheet: float = Field(10, ge=0)
    finish_cost_per_m2: float = Field(450, ge=0)
    margin_pct: float = Field(25, ge=0, le=500)
    # Coloured inlay: CNC pockets filled with pigmented resin, then sanded flush. Defaults are placeholders: set your own.
    resin_cost_per_ml: float = Field(5, ge=0)
    inlay_depth_mm: float = Field(2.5, gt=0, le=12)
    resin_waste: float = Field(1.3, ge=1, le=3, description="Resin mixed per resin used (spillage, sanding loss)")
    inlay_labour_per_100cm2: float = Field(900, ge=0, description="Pouring, curing and sanding, per 100 cm2 of coloured inlay")
    inlay_colour_setup: float = Field(150, ge=0, description="Mixing and matching each pigment colour")
    # Catalogue casting cost per add-on module, by type (placeholders: set your supplier's prices).
    addon_prices: Dict[str, float] = Field({"elephant": 2500, "peacock": 2000, "pillar_capital": 3000, "figure": 1500})

    @model_validator(mode="after")
    def _check(self) -> "NestingRequest":
        if self.spacing_mm < self.tool_diameter_mm:
            raise ValueError("spacing_mm must be at least the tool diameter so the cutter fits between parts")
        ids = [m.id for m in self.materials]
        if len(set(ids)) != len(ids):
            raise ValueError("material ids must be unique")
        unknown = {v for v in [*self.assignments.values(), *self.overrides.values()] if v not in ids}
        if unknown:
            raise ValueError(f"unknown material id(s): {', '.join(sorted(unknown))}")
        return self


class PlacedPiece(BaseModel):
    name: str
    label: str
    x_mm: float
    y_mm: float
    rotated: bool
    outline_mm: List[Tuple[float, float]]
    holes_mm: List[List[Tuple[float, float]]]
    carving_mm: List[List[Tuple[float, float]]] = []


class NestedSheet(BaseModel):
    index: int
    material_id: str
    material_name: str
    thickness_mm: float
    width_mm: float
    height_mm: float
    utilisation: float
    pieces: List[PlacedPiece]


class CncCheck(BaseModel):
    level: Literal["ok", "warning", "error"]
    title: str
    detail: str = ""


class MaterialLine(BaseModel):
    material_id: str
    name: str
    thickness_mm: float
    pieces: int
    sheets: int
    sheet_price: float
    cost: float
    passes: int


class InlayLine(BaseModel):
    name: str
    rgb: Tuple[int, int, int]
    area_cm2: float
    resin_ml: float
    cost: float


class AddonLine(BaseModel):
    name: str
    type: AddOnType
    price: float


class Quote(BaseModel):
    currency: str
    materials: List[MaterialLine] = []
    sheets: int
    sheet_cost: float
    cut_length_m: float
    passes: int
    machine_minutes: float
    machine_cost: float
    finish_area_m2: float
    finish_cost: float
    inlay: List[InlayLine] = []
    inlay_resin_ml: float = 0
    inlay_cost: float = 0
    addons: List[AddonLine] = []
    addon_cost: float = 0
    subtotal: float
    margin: float
    total: float


class NestingResult(BaseModel):
    revision: int
    request: NestingRequest
    sheets: List[NestedSheet]
    oversize: List[str]
    checks: List[CncCheck]
    quote: Quote
    artifact: Artifact


class MachineSettings(BaseModel):
    """CNC router settings for toolpaths / G-code (the cutter, feed and pass depth come from the nesting request)."""

    post: Literal["grbl", "mach3"] = Field("grbl", description="grbl → .nc, mach3 → .tap")
    spindle_rpm: int = Field(18000, ge=1000, le=60000)
    safe_z_mm: float = Field(10, gt=0, le=100, description="Rapid height above the material top")
    plunge_feed_mm_per_min: float = Field(800, gt=0, le=20000)
    breakthrough_mm: float = Field(0.5, ge=0, le=5, description="Cut this far into the spoilboard so parts release")
    direction: Literal["conventional", "climb"] = "conventional"
    tabs: bool = True
    tab_height_mm: float = Field(3, gt=0, le=20)
    tab_width_mm: float = Field(10, gt=0, le=100)
    carve_tool_diameter_mm: float = Field(3, gt=0, le=25)
    carve_depth_mm: float = Field(2, gt=0, le=25)
    carve_stepover: float = Field(0.4, gt=0.05, le=0.9, description="Pocket stepover as a fraction of the carving bit")


class CamRequest(BaseModel):
    nesting: NestingRequest = NestingRequest()
    machine: MachineSettings = MachineSettings()


class CamOperation(BaseModel):
    name: str
    kind: Literal["inside", "outside", "pocket"]
    tool: str
    depth_mm: float
    passes: int
    paths: int
    length_m: float
    minutes: float
    file: str


class ToolpathPreview(BaseModel):
    kind: Literal["inside", "outside", "pocket"]
    points: List[Tuple[float, float]]


class CamSheet(BaseModel):
    index: int
    material_name: str
    thickness_mm: float
    operations: List[CamOperation]
    minutes: float
    toolpaths: List[ToolpathPreview]


class CamResult(BaseModel):
    revision: int
    post: str
    sheets: List[CamSheet]
    minutes: float
    warnings: List[str] = []
    artifact: Artifact


class Detection(BaseModel):
    """Internal: persisted per job so corrections can re-render without re-running segmentation."""

    subject_bbox_px: Tuple[int, int, int, int]
    image_width: int
    image_height: int
    parts: List[DetectedPart]
    jaali_px: List[List[Tuple[float, float]]]  # all motif contours (cut-through jaali and surface carving)
    hole_like: List[bool] = []
    notes: List[str] = []  # photo-level messages (stitching, detail registration) shown with every revision
    silhouette_px: Optional[List[Tuple[float, float]]] = None  # mandir outline after background removal
    depth_estimate_mm: Optional[float] = None
    ignored: List[IgnoredPart] = []

class Job(BaseModel):
    id: str
    status: JobStatus
    stage: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    error: Optional[str] = None
    result: Optional[JobResult] = None


class JobCreated(BaseModel):
    id: str
    status: JobStatus
    status_url: str


class LibraryDesign(BaseModel):
    id: str
    role: str
    source: str
    aspect: float = Field(description="width / height")
    symmetry: float = Field(description="0-1 left/right mirror score")
