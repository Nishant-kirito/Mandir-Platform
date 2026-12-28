import logging
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps
from shapely.geometry import box

from ..core.config import Settings
from ..schemas import (
    Artifact, BBoxMM, Calibration, DesignRecord, DetectedPart, DetectedPartSummary, Detection, IgnoredPart, JobResult, MandirParameters,
    CutPiece, FitEvidence, ModelGeometry, ModelPart, PartLabel, PartSummary, SourceImage, StructuralPart,
)
from ..design.build_model import model_geometry, production_model
from ..design.fit import fit_design
from ..design.inventory import StructureInventory, read_inventory, reconcile
from ..design.sync import apply_valid, reserve_crown_space
from ..design.recognize import Recognizer
from ..design.sheet import render_svg, write_sheet_dxf
from ..design.compose import CABINET_MIN_CHANGE, cabinet_height_fraction, drawer_columns
from ..design.hybrid import traced_design
from ..design.template import build_design
from .scene import DepthEstimator, symmetry_axis
from .semantics import find_jaali_strips, refine_labels
from .semantics import drop_wall_parts
from .symmetry import drop_props, symmetrize
from .nesting import build_cut_pieces
from .calibration import PixelToMM, find_subject_bbox
from .export.coreldraw import write_coreldraw_macro
from .export.dxf import write_dxf
from .export.svg import write_svg
from .geometry import (
    LAYOUT_GAP_MM, build_front_parts, build_jaali, build_structural_parts, count_jaali_per_part, outline_mm, part_size,
)
from .regularize import regularize_parts
from .parts import classify, drop_contained, mask_to_polygon, select_parts
from .segmentation import MAX_DETECT_SIDE, Segmenter
from .types import MandirModel
from .background import ForegroundExtractor, mask_bbox
from .curves import fit_curved
from .selfcheck import assess
from .multiview import StitchError, apply_details, estimate_depth_mm, stitch_front
from .vectorize import centroids, extract_contours, filter_lattice, hole_like

log = logging.getLogger(__name__)

DXF_NAME = "mandir_production_ready.dxf"
MACRO_NAME = "import_macro.bas"
PREVIEW_NAME = "preview.svg"
SOURCE_NAME = "source.jpg"
NESTED_DXF_NAME = "nested_sheets.dxf"
DETECTION_NAME = "detection.json"
MODEL_NAME = "model.json"

# Served artifacts; DETECTION_NAME is internal and deliberately not listed.
ARTIFACT_MEDIA_TYPES = {
    DXF_NAME: "image/vnd.dxf",
    MACRO_NAME: "text/plain",
    PREVIEW_NAME: "image/svg+xml",
    SOURCE_NAME: "image/jpeg",
    NESTED_DXF_NAME: "image/vnd.dxf",
}
DOWNLOADABLE = (DXF_NAME, MACRO_NAME, PREVIEW_NAME)
SYMMETRIZE_MIN = 0.6  # mirror the traced parts only when the mandir is clearly symmetric
MAX_FRONT_PHOTOS = 8
MAX_DETAIL_PHOTOS = 8
SIDE_NAME = "side.jpg"
DETAIL_NAMES = [f"detail_{i}.jpg" for i in range(1, MAX_DETAIL_PHOTOS + 1)]
ARTIFACT_MEDIA_TYPES.update({SIDE_NAME: "image/jpeg", **{n: "image/jpeg" for n in DETAIL_NAMES}})
DESIGN_NAME = "design.json"  # internal
DEPTH_NAME = "depth.npy"
OVERLAY_NAME = "fit_overlay.jpg"
SHEET_SVG_NAME = "design_sheet.svg"
SHEET_DXF_NAME = "design_sheet.dxf"
ARTIFACT_MEDIA_TYPES.update({OVERLAY_NAME: "image/jpeg", SHEET_SVG_NAME: "image/svg+xml", SHEET_DXF_NAME: "image/vnd.dxf"})
GCODE_NAME = "gcode.zip"
ARTIFACT_MEDIA_TYPES[GCODE_NAME] = "application/zip"


def load_image(path: Path, max_side: int) -> np.ndarray:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((max_side, max_side))
        return np.array(img)


def load_source(job_dir: Path) -> np.ndarray:
    with Image.open(job_dir / SOURCE_NAME) as img:
        return np.array(img.convert("RGB"))


def _photo(job_dir: Path) -> Optional[np.ndarray]:
    try:
        return load_source(job_dir)
    except OSError:
        return None


def load_model(job_dir: Path) -> ModelGeometry:
    return ModelGeometry.model_validate_json((job_dir / MODEL_NAME).read_text())


def load_detection(job_dir: Path) -> Detection:
    return Detection.model_validate_json((job_dir / DETECTION_NAME).read_text())


def save_detection(job_dir: Path, detection: Detection) -> None:
    (job_dir / DETECTION_NAME).write_text(detection.model_dump_json())


def load_design(job_dir: Path) -> Optional[DesignRecord]:
    path = job_dir / DESIGN_NAME
    return DesignRecord.model_validate_json(path.read_text()) if path.exists() else None


def save_design(job_dir: Path, record: DesignRecord) -> None:
    (job_dir / DESIGN_NAME).write_text(record.model_dump_json())


def silhouette_mask(detection: Detection) -> Optional[np.ndarray]:
    if not detection.silhouette_px:
        return None
    mask = np.zeros((detection.image_height, detection.image_width), np.uint8)
    cv2.fillPoly(mask, [np.round(np.array(detection.silhouette_px)).astype(np.int32)], 1)
    return mask.astype(bool)


def fit_photo_design(
    image: np.ndarray,
    detection: Detection,
    params: MandirParameters,
    out_dir: Path,
    depth_estimator: Optional[DepthEstimator] = None,
    recognizer: Optional[Recognizer] = None,
    details: Sequence[np.ndarray] = (),
    depth: Optional[np.ndarray] = None,
    inventory: Optional[StructureInventory] = None,
) -> DesignRecord:
    """Fit the parametric template to the photo; writes the fit overlay (what was read where).

    `depth` is the already-estimated depth map of `image` (computed once per job); estimated here if not given."""
    if depth is None and depth_estimator is not None:
        depth = depth_estimator.relative_depth(image)
    warnings: List[str] = []
    if depth_estimator is not None and depth is None:
        warnings.append("Depth estimation was unavailable; doors and side panels at an angle may be missed.")
    res = fit_design(image, silhouette_mask(detection), depth, params, recognizer, details)
    if inventory is not None:   # a vision-language reading checks the geometric fit: counts, presence, never geometry
        res.params, vision_evidence = reconcile(res.params, inventory)
        res.evidence.extend(vision_evidence)
    if res.frame_px:
        try:
            fitted, reserved = reserve_crown_space(res.params, detection.parts, PixelToMM(tuple(res.frame_px), res.params.width_mm, res.params.height_mm))
        except ValueError:
            fitted, reserved = res.params, None   # the reserved heights would not fit: keep the fit as it was
        if reserved:
            res.params = fitted
            res.evidence.append(FitEvidence(name="crown space", value=reserved, confidence=0.6, source="traced pillar tops"))
    if res.frame_px:   # drawer columns read from the detected drawer fronts (the edge fit misses them on carved, white drawers)
        fx0, fy0, fx1, fy1 = res.frame_px
        boxes = []
        for part in detection.parts:
            if part.label.value != "drawer_front":
                continue
            xs, ys = [q[0] for q in part.polygon_px], [q[1] for q in part.polygon_px]
            if (min(ys) + max(ys)) / 2 > fy0 + 0.7 * (fy1 - fy0):
                boxes.append((min(xs) - fx0, min(ys) - fy0, max(xs) - fx0, max(ys) - fy0))
        frac = cabinet_height_fraction(boxes + [  # (the wide face may sit above the 70% line the column read uses)
            (min(q[0] for q in pt.polygon_px) - fx0, min(q[1] for q in pt.polygon_px) - fy0, max(q[0] for q in pt.polygon_px) - fx0, max(q[1] for q in pt.polygon_px) - fy0)
            for pt in detection.parts if pt.label.value == "drawer_front"], fx1 - fx0, fy1 - fy0)
        if frac:
            fitted_base = res.params.base_mm
            base = frac * res.params.height_mm
            if abs(base - fitted_base) > CABINET_MIN_CHANGE * max(fitted_base, 1.0):
                res.params, kept = apply_valid(res.params, {"base_mm": round(base, 1)})
                if kept:
                    res.evidence.append(FitEvidence(name="cabinet height", value=round(base), confidence=0.6, source="detected drawer fronts"))
        n = drawer_columns(boxes, fx1 - fx0)
        if n and n != res.params.drawers_across:
            res.params, kept = apply_valid(res.params, {"drawers_across": n})
            if kept:
                res.evidence.append(FitEvidence(name="drawer columns", value=n, confidence=0.6, source="detected drawer fronts"))
    Image.fromarray(res.overlay).save(out_dir / OVERLAY_NAME, quality=88)
    return DesignRecord(
        params=res.params, fitted=res.params, evidence=res.evidence, symmetry=round(res.symmetry, 2),
        warnings=warnings + res.warnings, frame_px=res.frame_px,
    )


def _extra_artifacts(out_dir: Path, url: Callable[[str], str]) -> List[Artifact]:
    return [Artifact(name=n, media_type=ARTIFACT_MEDIA_TYPES[n], url=url(n)) for n in (SHEET_SVG_NAME, SHEET_DXF_NAME) if (out_dir / n).exists()]


def write_design_sheets(record: DesignRecord, out_dir: Path, detection: Optional[Detection] = None) -> None:
    design = traced_design(build_design(record.params), detection, _photo(out_dir), record.frame_px)
    (out_dir / SHEET_SVG_NAME).write_text(render_svg(design, "in"))
    write_sheet_dxf(design, out_dir / SHEET_DXF_NAME, "in")


def render_design(
    record: DesignRecord,
    detection: Detection,
    out_dir: Path,
    artifact_url: Callable[[str], str],
    revision: int,
    result: JobResult,
) -> JobResult:
    """Make the parametric design the source of the DXF, preview, 3D model and cut list (traced parts are kept)."""
    design = traced_design(build_design(record.params), detection, _photo(out_dir), record.frame_px)  # template + the photo's crown and carving
    model = production_model(design)
    write_dxf(model, out_dir / DXF_NAME)
    write_svg(model, out_dir / PREVIEW_NAME)
    write_coreldraw_macro(out_dir / MACRO_NAME, DXF_NAME)
    write_design_sheets(record, out_dir, detection)
    geometry = model_geometry(design, revision)
    (out_dir / MODEL_NAME).write_text(geometry.model_dump_json())

    def url(name: str) -> str:
        return f"{artifact_url(name)}?rev={revision}"

    return result.model_copy(update=dict(
        revision=revision,
        parameters=geometry.parameters,
        cut_parts=[PartSummary(name=c.name, kind=c.label, width_mm=c.width_mm, height_mm=c.height_mm) for c in geometry.cut_pieces]
        + [PartSummary(name=n, kind=k, width_mm=w, height_mm=h) for n, k, w, h in design.addons],
        jaali_exported=sum(len(c.holes_mm) for c in geometry.cut_pieces),
        carving_exported=sum(len(c.carving_mm) for c in geometry.cut_pieces),
        artifacts=[Artifact(name=n, media_type=ARTIFACT_MEDIA_TYPES[n], url=url(n)) for n in DOWNLOADABLE] + _extra_artifacts(out_dir, url),
        source="design",
        warnings=list(detection.notes) + record.warnings + design.notes,
    ))


def _fit_to(depth: np.ndarray, shape) -> np.ndarray:
    h, w = shape
    return depth if depth.shape == (h, w) else cv2.resize(depth, (w, h), interpolation=cv2.INTER_AREA)


def pair_labels(labels: List[str], partner: Sequence[Optional[int]]) -> List[str]:
    """Mirror twins are the same kind of part: where only one was recognised, the other takes its label."""
    out = list(labels)
    for i, p in enumerate(partner):
        if p is None or p == i or p >= len(out):
            continue
        if out[i] == "panel" and out[p] != "panel":
            out[i] = out[p]
        elif out[p] == "panel" and out[i] != "panel":
            out[p] = out[i]
    return out


def detect(
    image: np.ndarray,
    segmenter: Segmenter,
    key: str,
    details: Sequence[np.ndarray] = (),
    foreground: Optional[ForegroundExtractor] = None,
    depth: Optional[np.ndarray] = None,
    recognizer: Optional[Recognizer] = None,
) -> Detection:
    """Separate the mandir from its surroundings, then find, coalesce and label its parts and motifs.

    Parts are detected at up to MAX_DETECT_SIDE px (SAM's own working resolution); motif contours use the full image.
    `depth` (relative inverse depth, any resolution) keeps parts on different depth planes from being merged.
    `recognizer` (CLIP) names parts the geometric rules leave as generic panels.
    """
    h, w = image.shape[:2]
    scale = min(1.0, MAX_DETECT_SIDE / max(h, w))
    work = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else image
    notes: List[str] = []

    fg_work = foreground.silhouette(work) if foreground is not None else None
    fg = None
    silhouette_px = None
    if fg_work is not None:
        fg = cv2.resize(fg_work.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool) if scale < 1 else fg_work
        subject = mask_bbox(fg)
        contours, _ = cv2.findContours(fg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outline, _ = fit_curved(max(contours, key=cv2.contourArea)[:, 0, :])
        silhouette_px = [(round(x, 1), round(y, 1)) for x, y in outline]
    else:
        subject = find_subject_bbox(image)
        if foreground is not None:
            notes.append("Could not separate the mandir from the background; check the mandir frame.")

    jaali_px = filter_lattice(extract_contours(image, subject), subject)
    if fg is not None:  # wall texture, curtain folds and floor tiles are not motifs
        jaali_px = [p for p in jaali_px if fg[min(int(np.mean([q[1] for q in p])), h - 1), min(int(np.mean([q[0] for q in p])), w - 1)]]
    holes = hole_like(image, jaali_px)
    if details:
        jaali_px, holes, res = apply_details(image, jaali_px, holes, details)
        notes += res.warnings
        if res.applied:
            notes.append(f"Used {res.applied} close-up photo(s) for sharper motifs ({res.added} contours).")

    # Part detection on the working-resolution image.
    subject_w = tuple(int(round(v * scale)) for v in subject)
    hsv = cv2.cvtColor(work, cv2.COLOR_RGB2HSV)
    jaali_c = centroids([p for p, hl in zip(jaali_px, holes) if hl]) * scale  # see-through motifs only
    motif_c = centroids(jaali_px) * scale
    depth_work = _fit_to(depth, work.shape[:2]) if depth is not None else None
    masks = select_parts(
        segmenter.auto_segment(f"{key}:detect", work, subject_w, fg_work), subject_w, work, fg_work, depth_work
    )
    region = fg_work if fg_work is not None else np.ones(work.shape[:2], bool)
    ignored: List[IgnoredPart] = []

    def note_ignored(dropped, reason: str) -> None:
        for m in dropped:
            poly = [(round(x / scale, 1), round(y / scale, 1)) for x, y in mask_to_polygon(m)]
            if len(poly) >= 3:
                ignored.append(IgnoredPart(polygon_px=poly, reason=reason))

    masks, walls = drop_wall_parts(work, masks, subject_w, recognizer)  # architecture behind the mandir is not part of it
    if walls:
        note_ignored(walls, "Looks like an arch or niche on the wall behind the mandir, not part of it")
        notes.append(f"Ignored {len(walls)} part(s) that look like an arch or niche on the wall behind the mandir.")

    # The mandir is mirror-symmetric: pair parts across its axis, and carve a missing twin out of a part that
    # colour-merging fused with its neighbour.
    partner: List[Optional[int]] = [None] * len(masks)
    if fg_work is not None and masks:
        axis_x, symmetry = symmetry_axis(work, fg_work, depth_work)
        if symmetry >= SYMMETRIZE_MIN:
            masks, partner = symmetrize(masks, axis_x, symmetry, fg_work)
            before_masks = list(masks)
            masks, partner = drop_props(masks, partner, axis_x, fg_work)
            if len(masks) < len(before_masks):
                gone = [m for m in before_masks if all(m is not k for k in masks)]
                note_ignored(gone, "Stands alone beside the mandir with no mirror twin (lamp, vase or wall feature)")
                notes.append(f"Ignored {len(gone)} part(s) beside the mandir (lamp, vase or wall) that have no mirror twin.")
            notes.append(f"Parts mirrored about the symmetry axis (x = {axis_x / scale:.0f} px, symmetry {symmetry:.2f}).")

    fg_median_v = float(np.median(hsv[..., 2][region])) / 255
    fg_median_s = float(np.median(hsv[..., 1][region])) / 255
    labels = [classify(m, subject_w, hsv, jaali_c, fg_median_v, motif_c, fg_median_s) for m in masks]
    labels = refine_labels(work, masks, labels, subject_w, recognizer)  # what generic parts actually are, via CLIP
    labels = find_jaali_strips(work, masks, labels, recognizer)   # pierced screens beside the pillars
    labels = pair_labels(labels, partner)
    before_masks = list(masks)
    masks, labels = drop_contained(masks, labels, subject_w, work, int(region.sum()))
    note_ignored([m for m in before_masks if all(m is not k for k in masks)],
                 "Sits inside a larger part in the same colour: treated as relief carving on it, not a separate part")

    polys = [
        ([(round(x / scale, 1), round(y / scale, 1)) for x, y in mask_to_polygon(m)], label)
        for m, label in zip(masks, labels)
    ]
    # Top-to-bottom, left-to-right reads naturally in the editor list.
    polys = sorted((p for p in polys if len(p[0]) >= 3), key=lambda p: (min(y for _, y in p[0]) // 20, min(x for x, _ in p[0])))
    parts = [
        DetectedPart(id=f"p{i + 1}", label=PartLabel(label), source="auto", polygon_px=poly)
        for i, (poly, label) in enumerate(polys)
    ]
    detection = Detection(
        subject_bbox_px=subject,
        image_width=w,
        image_height=h,
        parts=parts,
        jaali_px=jaali_px,
        hole_like=holes,
        notes=notes,
        silhouette_px=silhouette_px,
        ignored=ignored,
    )
    quality = assess(detection)
    log.info("parse quality: coverage %.2f, generic %.2f, symmetry %.2f, %s", quality.coverage, quality.generic, quality.symmetry, quality.by_label)
    notes.extend(quality.warnings)
    return detection


def split_motifs(front, labels, motifs):
    """Motifs inside a jaali insert are cut through; everything else is surface carving (V-carve)."""
    by_area = sorted(front.items(), key=lambda kv: kv[1].outline.area)
    cut, carving = [], []
    for m in motifs:
        owner = next((pid for pid, part in by_area if part.outline.contains(m.centroid)), None)
        (cut if owner is not None and labels[owner] == PartLabel.jaali_insert else carving).append(m)
    return cut, carving


def render(
    detection: Detection,
    params: MandirParameters,
    settings: Settings,
    out_dir: Path,
    artifact_url: Callable[[str], str],
    revision: int,
) -> JobResult:
    """Build calibrated geometry from the (possibly user-corrected) detection and write all artifacts."""
    warnings: List[str] = list(detection.notes)
    subject = detection.subject_bbox_px
    if subject == (0, 0, detection.image_width, detection.image_height):
        warnings.append("Could not isolate the mandir from the background; calibration uses the full image.")
    cal = PixelToMM(subject, params.width_mm, params.height_mm)
    frame = box(0, 0, params.width_mm, params.height_mm)

    fitted = regularize_parts(
        ((p.id, p.polygon_px, p.shape.value, p.label.value) for p in detection.parts), subject
    )
    front = build_front_parts(detection.parts, fitted, cal, params)
    jaali, jaali_detected = build_jaali(
        detection.jaali_px, cal, params, settings.min_jaali_area_mm2, settings.max_jaali_paths
    )
    if jaali_detected > len(jaali):
        warnings.append(f"Exported the largest {len(jaali)} of {jaali_detected} jaali/carving contours (limit reached).")
    if not front:
        warnings.append("No front parts to cut. Add parts in the editor or change their labels.")
    labels = {p.id: p.label for p in detection.parts}
    jaali, carving = split_motifs(front, labels, jaali)
    jaali_counts = count_jaali_per_part(front, jaali + carving)

    model = MandirModel(
        front_parts=list(front.values()),
        structural_parts=build_structural_parts(params, origin_x=params.width_mm + LAYOUT_GAP_MM),
        jaali=jaali,
        carving=carving,
    )
    write_dxf(model, out_dir / DXF_NAME)
    write_svg(model, out_dir / PREVIEW_NAME)
    write_coreldraw_macro(out_dir / MACRO_NAME, DXF_NAME)

    def ring(poly) -> list:
        return [(round(x, 2), round(y, 2)) for x, y in list(poly.exterior.coords)[:-1]]

    pieces, orphan_jaali = build_cut_pieces(
        front, {pid: labels[pid].value for pid in front}, jaali, model.structural_parts, params, carving
    )
    if orphan_jaali:
        warnings.append(f"{orphan_jaali} carving contours are not inside any cut part and are left out of the nested sheets.")

    geometry = ModelGeometry(
        revision=revision,
        parameters=params,
        front_parts=[
            ModelPart(id=pid, name=part.name, label=labels[pid], outline_mm=ring(part.outline)) for pid, part in front.items()
        ],
        structural_parts=[
            StructuralPart(name=p.name, width_mm=round(part_size(p)[0], 1), height_mm=round(part_size(p)[1], 1))
            for p in model.structural_parts
        ],
        jaali_mm=[ring(j) for j in jaali],
        carving_mm=[ring(c) for c in carving],
        cut_pieces=[
            CutPiece(
                name=p.name, label=p.label, width_mm=round(p.size[0], 1), height_mm=round(p.size[1], 1),
                outline_mm=ring(p.outline), holes_mm=[ring(h) for h in p.holes], carving_mm=[ring(c) for c in p.carving],
            )
            for p in pieces
        ],
        orphan_jaali=orphan_jaali,
    )
    (out_dir / MODEL_NAME).write_text(geometry.model_dump_json())

    summaries = []
    for p in detection.parts:
        if p.id not in fitted:
            warnings.append(f"Part {p.id} has an invalid outline and was skipped.")
            continue
        poly_px, kind = fitted[p.id]
        outline = front[p.id].outline if p.id in front else outline_mm(poly_px, cal, frame)
        minx, miny, maxx, maxy = outline.bounds if outline is not None else (0.0, 0.0, 0.0, 0.0)
        summaries.append(DetectedPartSummary(
            **p.model_dump(),
            outline_px=[(round(x, 1), round(y, 1)) for x, y in list(poly_px.exterior.coords)[:-1]],
            fitted_shape=kind,
            cut=p.id in front,
            area_mm2=round(outline.area, 1) if outline is not None else 0.0,
            bbox_mm=BBoxMM(min_x=round(minx, 1), min_y=round(miny, 1), max_x=round(maxx, 1), max_y=round(maxy, 1)),
            jaali_paths=jaali_counts.get(p.id, 0),
        ))

    cut_parts = []
    for part in model.all_parts:
        w, h = part_size(part)
        cut_parts.append(PartSummary(name=part.name, kind=part.kind, width_mm=round(w, 1), height_mm=round(h, 1)))

    def url(name: str) -> str:
        return f"{artifact_url(name)}?rev={revision}"

    return JobResult(
        revision=revision,
        parameters=params,
        calibration=Calibration(
            subject_bbox_px=list(subject), mm_per_px_x=round(cal.sx, 4), mm_per_px_y=round(cal.sy, 4)
        ),
        image=SourceImage(url=url(SOURCE_NAME), width=detection.image_width, height=detection.image_height),
        detected_parts=summaries,
        ignored_parts=detection.ignored,
        cut_parts=cut_parts,
        jaali_detected=jaali_detected,
        jaali_exported=len(jaali),
        carving_exported=len(carving),
        artifacts=[Artifact(name=n, media_type=ARTIFACT_MEDIA_TYPES[n], url=url(n)) for n in DOWNLOADABLE] + _extra_artifacts(out_dir, url),
        source="trace",
        photos=[
            Artifact(name=n, media_type="image/jpeg", url=url(n))
            for n in [SOURCE_NAME, SIDE_NAME, *DETAIL_NAMES]
            if (out_dir / n).exists()
        ],
        depth_estimate_mm=detection.depth_estimate_mm,
        silhouette_px=detection.silhouette_px,
        warnings=warnings,
    )


def run_pipeline(
    front_paths: Sequence[Path],
    params: MandirParameters,
    segmenter: Segmenter,
    settings: Settings,
    out_dir: Path,
    key: str,
    artifact_url: Callable[[str], str],
    on_stage: Callable[[str], None] = lambda _: None,
    side_path: Optional[Path] = None,
    detail_paths: Sequence[Path] = (),
    foreground: Optional[ForegroundExtractor] = None,
    depth_estimator: Optional[DepthEstimator] = None,
    recognizer: Optional[Recognizer] = None,
) -> JobResult:
    on_stage("loading_image")
    fronts = [load_image(p, settings.max_image_side_px) for p in front_paths]
    notes: List[str] = []
    if len(fronts) > 1:
        on_stage("stitching")
        try:
            image = stitch_front(fronts)
            notes.append(f"Stitched {len(fronts)} front photos into one.")
        except StitchError as exc:
            image = fronts[0]
            notes.append(f"Could not stitch the front photos ({exc}); used the first one only.")
    else:
        image = fronts[0]
    if max(image.shape[:2]) > settings.max_image_side_px:
        pil = Image.fromarray(image)
        pil.thumbnail((settings.max_image_side_px, settings.max_image_side_px))
        image = np.array(pil)
    # The served source image is exactly the array we segment, so editor clicks map 1:1 to pixels.
    Image.fromarray(image).save(out_dir / SOURCE_NAME, quality=92)

    details = [load_image(p, settings.max_image_side_px) for p in detail_paths]
    for name, d in zip(DETAIL_NAMES, details):
        Image.fromarray(d).save(out_dir / name, quality=90)

    on_stage("detecting_parts")
    depth = None
    if depth_estimator is not None:  # estimated once: it separates same-colour boards and feeds the design fit
        depth = depth_estimator.relative_depth(image)
        if depth is not None:   # kept with the job: the design panel estimates each board's setback from it
            try:
                np.save(out_dir / DEPTH_NAME, depth.astype(np.float16))
            except OSError:
                log.warning("could not save the depth map")
    detection = detect(image, segmenter, key, details, foreground, depth, recognizer)
    detection.notes[:0] = notes

    if side_path is not None:
        side = load_image(side_path, settings.max_image_side_px)
        Image.fromarray(side).save(out_dir / SIDE_NAME, quality=90)
        detection.depth_estimate_mm = estimate_depth_mm(side, params.height_mm)
        if detection.depth_estimate_mm and abs(detection.depth_estimate_mm - params.depth_mm) > 0.25 * params.depth_mm:
            detection.notes.append(
                f"The side photo suggests a depth of about {detection.depth_estimate_mm:.0f} mm "
                f"(you entered {params.depth_mm:.0f} mm)."
            )
    save_detection(out_dir, detection)

    on_stage("fitting_design")
    record = None
    try:
        inventory = read_inventory(image, out_dir, model=settings.vlm_model) if settings.vlm_inventory else None
        record = fit_photo_design(image, detection, params, out_dir, depth_estimator, recognizer, details, depth, inventory)
        save_design(out_dir, record)
        write_design_sheets(record, out_dir, detection)
    except Exception:
        log.exception("design fitting failed")
        detection.notes.append("Could not fit a parametric design to this photo; the traced parts are used instead.")

    on_stage("exporting")
    result = render(detection, params, settings, out_dir, artifact_url, revision=1)
    if record is not None and settings.default_source == "design":
        result = render_design(record, detection, out_dir, artifact_url, 1, result)
    return result
