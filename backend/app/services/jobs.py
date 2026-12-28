import logging
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from ..core.config import Settings
from ..pipeline.background import ForegroundExtractor
from ..pipeline.parts import classify, clean_mask, mask_to_polygon
from ..pipeline.regularize import merge_outlines, regularize, split_polygon
from ..pipeline.cam import generate_cam
from ..design.inventory import read_inventory
from ..design.depths import board_depths, estimate_board_depths
from ..design.sync import params_from_parts
from ..eval.score import score
from ..pipeline.calibration import PixelToMM
from ..pipeline.quote import plan_production
from ..design.build_model import component_summaries, reference_parts
from ..design.recognize import Recognizer
from ..design.sheet import render_svg, write_sheet_dxf
from ..design.hybrid import traced_design
from ..design.template import build_design
from ..pipeline.run import (
    fit_photo_design, write_design_sheets,
    DEPTH_NAME, GCODE_NAME, NESTED_DXF_NAME, OVERLAY_NAME, SHEET_SVG_NAME, _photo, load_design, load_detection, load_model, load_source, render,
    render_design, run_pipeline, save_design, save_detection,
)
from ..pipeline.scene import DepthEstimator
from ..pipeline.segmentation import Segmenter
from ..pipeline.vectorize import centroids
from ..schemas import (
    CamRequest, CamResult, DesignParams, DesignState, DetectedPart, EditablePart, Job, JobResult, JobStatus, MandirParameters, ModelGeometry,
    NestingRequest, NestingResult, PartLabel, PartShape, ScoreReport,
)
from .storage import ArtifactStore

log = logging.getLogger(__name__)

UPLOAD_PREFIX = "input_"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class JobNotFound(Exception):
    pass


class JobNotReady(Exception):
    pass


class NothingSegmented(Exception):
    pass


class NoDesign(Exception):
    pass


class JobService:
    """In-process job queue. Swap for a Redis/arq-backed implementation with the same methods to scale out."""

    def __init__(
        self,
        settings: Settings,
        segmenter: Segmenter,
        store: ArtifactStore,
        artifact_url: Callable[[str, str], str],
        foreground: Optional["ForegroundExtractor"] = None,
        depth_estimator: Optional[DepthEstimator] = None,
        recognizer: Optional[Recognizer] = None,
    ):
        self.foreground = foreground
        self.depth_estimator = depth_estimator
        self.recognizer = recognizer
        self.settings = settings
        self.segmenter = segmenter
        self.store = store
        self.artifact_url = artifact_url
        self._jobs: "OrderedDict[str, Job]" = OrderedDict()
        self._lock = threading.Lock()
        self._render_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=settings.job_workers, thread_name_prefix="mandir-job")

    def warmup(self) -> None:
        # Runs on the job executor so startup is non-blocking and early jobs simply queue behind it.
        self._executor.submit(self._safe_warmup)

    def _safe_warmup(self) -> None:
        for model in (self.segmenter, self.foreground, self.depth_estimator, self.recognizer):
            if model is None:
                continue
            try:
                model.warmup()
            except Exception:
                log.exception("model warmup failed")

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def submit(
        self, fronts: List[bytes], params: MandirParameters, side: Optional[bytes] = None, details: List[bytes] = ()
    ) -> Job:
        job_id = str(uuid.uuid4())
        job_dir = self.store.job_dir(job_id)

        def save(name: str, data: bytes) -> Path:
            path = job_dir / f"{UPLOAD_PREFIX}{name}"
            path.write_bytes(data)
            return path

        inputs = {
            "fronts": [save(f"front_{i}", b) for i, b in enumerate(fronts)],
            "side": save("side", side) if side else None,
            "details": [save(f"detail_{i}", b) for i, b in enumerate(details)],
        }
        job = Job(id=job_id, status=JobStatus.queued, created_at=_now(), updated_at=_now())
        with self._lock:
            self._jobs[job_id] = job
            self._evict_old()
        self._executor.submit(self._run, job_id, job_dir, params, inputs)
        log.info("job queued", extra={"job_id": job_id})
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job else None

    def _ready_job(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job is None:
            raise JobNotFound(job_id)
        if job.status != JobStatus.succeeded or job.result is None:
            raise JobNotReady(job_id)
        return job

    def model(self, job_id: str) -> ModelGeometry:
        self._ready_job(job_id)
        return load_model(self.store.job_dir(job_id))

    def nesting(self, job_id: str, req: NestingRequest) -> NestingResult:
        """Nest the latest saved revision onto sheets, run CNC checks and price it."""
        self._ready_job(job_id)
        job_dir = self.store.job_dir(job_id)
        with self._render_lock:
            return plan_production(
                load_model(job_dir), req, job_dir, NESTED_DXF_NAME, lambda name: self.artifact_url(job_id, name)
            )

    def toolpaths(self, job_id: str, req: CamRequest) -> CamResult:
        """Nest the latest revision, then generate toolpaths and G-code per sheet (zip with a setup sheet)."""
        self._ready_job(job_id)
        job_dir = self.store.job_dir(job_id)
        url = lambda name: self.artifact_url(job_id, name)  # noqa: E731
        with self._render_lock:
            model = load_model(job_dir)
            nested = plan_production(model, req.nesting, job_dir, NESTED_DXF_NAME, url)
            result = generate_cam(nested.sheets, req, model.revision, job_dir / GCODE_NAME, url, f"Mandir Studio job {job_id[:8]}")
        if nested.oversize:
            result.warnings.insert(0, f"{len(nested.oversize)} parts are larger than their sheet and have no toolpaths.")
        result.artifact.url += f"?v={int(time.time() * 1000)}"
        return result

    @staticmethod
    def _editable(part: DetectedPart) -> EditablePart:
        poly, kind = regularize(part.polygon_px, part.shape.value, part.label.value)
        if poly is None:
            raise ValueError("outline is not a valid polygon")
        outline = [(round(x, 1), round(y, 1)) for x, y in list(poly.exterior.coords)[:-1]]
        return EditablePart(**part.model_dump(), outline_px=outline, fitted_shape=kind)

    def outline_part(self, job_id: str, part: DetectedPart) -> EditablePart:
        """Preview the cut outline for a part (e.g. after changing its shape) without saving."""
        self._ready_job(job_id)
        return self._editable(part)

    def merge_parts(self, job_id: str, parts: List[DetectedPart]) -> EditablePart:
        """Group several parts into one (e.g. a pillar detected as two pieces). Label comes from the largest part."""
        self._ready_job(job_id)
        detection = load_detection(self.store.job_dir(job_id))
        try:
            merged = merge_outlines([p.polygon_px for p in parts], detection.subject_bbox_px)
        except Exception as exc:  # noqa: BLE001  (a geometry failure must reach the editor as a message, not a server error)
            raise ValueError(f"these parts cannot be grouped as one outline ({type(exc).__name__}); try fewer parts at a time") from exc
        if len(merged) < 3:
            raise ValueError("selected parts do not form a valid outline")

        def area(p: DetectedPart) -> float:
            pts = p.polygon_px
            return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))) / 2

        largest = max(parts, key=area)
        part = DetectedPart(id=f"g{uuid.uuid4().hex[:8]}", label=largest.label, source="user", polygon_px=merged, members=parts)
        return self._editable(part)

    def split_part(self, job_id: str, part: DetectedPart, line_px: List[Tuple[float, float]]) -> List[EditablePart]:
        """Cut a part in two (or more) along a line drawn across it. Pieces keep the part's type."""
        self._ready_job(job_id)
        pieces = split_polygon(part.polygon_px, line_px)
        if len(pieces) < 2:
            raise ValueError("draw the line all the way across the part to split it")
        shape = part.shape if part.shape.value in ("custom", "rectangle", "freeform") else PartShape.auto
        return [
            self._editable(DetectedPart(
                id=f"s{uuid.uuid4().hex[:8]}", label=part.label, source="user", shape=shape,
                polygon_px=[(round(x, 1), round(y, 1)) for x, y in poly],
            ))
            for poly in pieces
        ]

    def segment_point(self, job_id: str, x: int, y: int) -> EditablePart:
        """Segment the part under a click on the job's source image and suggest a label."""
        self._ready_job(job_id)
        job_dir = self.store.job_dir(job_id)
        image = load_source(job_dir)
        detection = load_detection(job_dir)
        h, w = image.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError(f"point ({x}, {y}) is outside the {w}x{h} image")

        mask = clean_mask(self.segmenter.segment_point(job_id, image, (x, y)))
        polygon = mask_to_polygon(mask) if mask is not None else []
        if not polygon:
            raise NothingSegmented(job_id)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        label = classify(mask, detection.subject_bbox_px, hsv, centroids(detection.jaali_px))
        return self._editable(
            DetectedPart(id=f"u{uuid.uuid4().hex[:8]}", label=PartLabel(label), source="user", polygon_px=polygon)
        )

    def update_parts(
        self,
        job_id: str,
        parts: List[DetectedPart],
        frame_px: Optional[Tuple[float, float, float, float]] = None,
        parameters: Optional[MandirParameters] = None,
        sync_design: bool = False,
    ) -> Job:
        """Replace the job's parts with the user's corrected set and regenerate all artifacts (same output source)."""
        job = self._ready_job(job_id)
        job_dir = self.store.job_dir(job_id)
        with self._render_lock:
            detection = load_detection(job_dir)
            max_x, max_y = detection.image_width - 1, detection.image_height - 1
            clipped = [
                p.model_copy(update={"polygon_px": [(min(max(x, 0), max_x), min(max(y, 0), max_y)) for x, y in p.polygon_px]})
                for p in parts
            ]
            update: dict = {"parts": clipped}
            if frame_px is not None:
                x0, y0, x1, y1 = (int(round(v)) for v in frame_px)
                x0, x1 = sorted((min(max(x0, 0), max_x + 1), min(max(x1, 0), max_x + 1)))
                y0, y1 = sorted((min(max(y0, 0), max_y + 1), min(max(y1, 0), max_y + 1)))
                if x1 - x0 < 10 or y1 - y0 < 10:
                    raise ValueError("mandir frame is too small")
                update["subject_bbox_px"] = (x0, y0, x1, y1)
            detection = detection.model_copy(update=update)
            save_detection(job_dir, detection)
            # Editing traced parts never changes what drives the outputs; that is an explicit choice (set_source).
            source = job.result.source if load_design(job_dir) is not None else "trace"
            record, synced = None, []
            if sync_design and load_design(job_dir) is not None:
                record, synced = self._sync_design(job_dir, detection)
            result = self._rerender(job_id, job, source, record=record, params=parameters)
            if synced:
                result = result.model_copy(update={"warnings": [*result.warnings, "Design updated from your parts: " + "; ".join(synced) + "."]})
        self._update(job_id, result=result)
        return self.get(job_id)

    def _sync_design(self, job_dir, detection):
        """Apply what the corrected parts say (pillar widths, drawer and shelf counts) to the saved design."""
        record = load_design(job_dir)
        p = record.params
        frame = tuple(record.frame_px) if record.frame_px else tuple(detection.subject_bbox_px)
        params, notes = params_from_parts(p, detection.parts, PixelToMM(frame, p.width_mm, p.height_mm))
        if not notes:
            return None, []
        record = record.model_copy(update={"params": params, "revision": record.revision + 1})
        save_design(job_dir, record)
        return record, notes

    # ------------------------------------------------------------------ parametric design

    def _design_record(self, job_id: str):
        record = load_design(self.store.job_dir(job_id))
        if record is None:
            raise NoDesign(job_id)
        return record

    def design(self, job_id: str) -> DesignState:
        self._ready_job(job_id)
        record = self._design_record(job_id)
        job_dir = self.store.job_dir(job_id)
        rev = f"?rev={record.revision}"
        design = self._design(job_id, record.params)
        return DesignState(
            revision=record.revision,
            params=record.params,
            fitted=record.fitted,
            evidence=record.evidence,
            components=component_summaries(design),
            reference=reference_parts(design),
            boards=self._board_depths(job_id, design, record),
            symmetry=record.symmetry,
            sheet_url=self.artifact_url(job_id, SHEET_SVG_NAME) + rev,
            overlay_url=self.artifact_url(job_id, OVERLAY_NAME) + rev if (job_dir / OVERLAY_NAME).exists() else None,
            warnings=record.warnings,
        )

    def _board_depths(self, job_id: str, design, record):
        """Each board's current placement in depth, with a suggestion from the saved depth map when there is one."""
        job_dir = self.store.job_dir(job_id)
        suggestions = {}
        path = job_dir / DEPTH_NAME
        if not path.exists() and self.depth_estimator is not None:   # a job from before depth maps were kept: estimate once and cache
            try:
                est = self.depth_estimator.relative_depth(_photo(job_dir))
                if est is not None:
                    np.save(path, est.astype(np.float16))
            except Exception:  # noqa: BLE001
                log.exception("could not estimate the depth map for an older job")
        if path.exists():
            try:
                detection = load_detection(job_dir)
                hw = (detection.image_height, detection.image_width)
                sil = None
                if detection.silhouette_px:
                    sil = np.zeros(hw, np.uint8)
                    cv2.fillPoly(sil, [np.round(np.array(detection.silhouette_px)).astype(np.int32)], 1)
                    sil = sil.astype(bool)
                frame = record.frame_px or tuple(detection.subject_bbox_px)
                suggestions = estimate_board_depths(design, np.load(path), frame, sil, hw)
            except Exception:  # noqa: BLE001  (a suggestion is optional; never fail the design panel over it)
                log.exception("could not estimate board depths")
        return board_depths(design, suggestions)

    def _design(self, job_id: str, params: DesignParams):
        """The template design for these parameters plus the photo's crown outline, figures and carving."""
        job_dir = self.store.job_dir(job_id)
        frame = self._design_record(job_id).frame_px
        return traced_design(build_design(params), load_detection(job_dir), _photo(job_dir), frame)

    def design_report(self, job_id: str) -> Tuple[ScoreReport, bytes]:
        """How closely the saved design matches the photo, with an overlay image (JPEG)."""
        self._ready_job(job_id)
        job_dir = self.store.job_dir(job_id)
        record = self._design_record(job_id)
        detection, photo = load_detection(job_dir), _photo(job_dir)
        frame = tuple(record.frame_px) if record.frame_px else tuple(detection.subject_bbox_px)
        report, overlay = score(traced_design(build_design(record.params), detection, photo, frame), detection, frame, photo)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
        return report, buf.tobytes()

    def preview_design(self, job_id: str, params: DesignParams, units: str) -> str:
        """Sheet for unsaved parameters (live editing); nothing is written."""
        return render_svg(self._design(job_id, params), units)

    def design_sheet(self, job_id: str, units: str, fmt: str) -> bytes:
        self._ready_job(job_id)
        design = self._design(job_id, self._design_record(job_id).params)
        if fmt == "svg":
            return render_svg(design, units).encode()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sheet.dxf"
            write_sheet_dxf(design, path, units)
            return path.read_bytes()

    def _rerender(self, job_id: str, job: Job, source: str, record=None, params: Optional[MandirParameters] = None) -> JobResult:
        job_dir = self.store.job_dir(job_id)
        detection = load_detection(job_dir)
        revision = job.result.revision + 1
        url = lambda name: self.artifact_url(job_id, name)  # noqa: E731
        result = render(detection, params or job.result.parameters, self.settings, job_dir, artifact_url=url, revision=revision)
        if source == "design":
            result = render_design(record or self._design_record(job_id), detection, job_dir, url, revision, result)
        return result

    def update_design(self, job_id: str, params: DesignParams) -> Job:
        """Save edited design parameters; the design becomes the source of the 3D model, cut list and DXF."""
        job = self._ready_job(job_id)
        with self._render_lock:
            record = self._design_record(job_id)
            record = record.model_copy(update={"params": params, "revision": record.revision + 1})
            save_design(self.store.job_dir(job_id), record)
            result = self._rerender(job_id, job, "design", record)
        self._update(job_id, result=result)
        return self.get(job_id)

    def refit_design(self, job_id: str) -> Job:
        """Fit the parametric design to the photo again with the current pipeline (older jobs keep the fit they were made with).
        What the user chose by hand (depth placement, a chosen library back panel) is carried over."""
        job = self._ready_job(job_id)
        job_dir = self.store.job_dir(job_id)
        with self._render_lock:
            old = load_design(job_dir)
            detection = load_detection(job_dir)
            inventory = read_inventory(_photo(job_dir), job_dir, model=self.settings.vlm_model) if self.settings.vlm_inventory else None
            record = fit_photo_design(_photo(job_dir), detection, job.result.parameters, job_dir, self.depth_estimator, self.recognizer,
                                      (), None, inventory)
            if old is not None:
                keep = {k: getattr(old.params, k) for k in ("depth_overrides", "back_library_id")}
                try:
                    record = record.model_copy(update={"params": DesignParams.model_validate({**record.params.model_dump(), **{k: (v.model_dump() if hasattr(v, "model_dump") else v) for k, v in keep.items()}}),
                                                       "revision": old.revision + 1})
                except ValueError:
                    record = record.model_copy(update={"revision": old.revision + 1})
            save_design(job_dir, record)
            write_design_sheets(record, job_dir, detection)
            result = self._rerender(job_id, job, job.result.source if job.result.source == "design" else "design", record)
        self._update(job_id, result=result)
        return self.get(job_id)

    def set_source(self, job_id: str, source: str) -> Job:
        job = self._ready_job(job_id)
        with self._render_lock:
            if source == "design":
                self._design_record(job_id)
            result = self._rerender(job_id, job, source)
        self._update(job_id, result=result)
        return self.get(job_id)

    def _update(self, job_id: str, **changes) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                self._jobs[job_id] = job.model_copy(update={**changes, "updated_at": _now()})

    def _evict_old(self) -> None:
        while len(self._jobs) > self.settings.max_jobs_retained:
            old_id, old = next(iter(self._jobs.items()))
            if old.status in (JobStatus.queued, JobStatus.running):
                break
            self._jobs.pop(old_id)
            self.store.delete(old_id)

    def _run(self, job_id: str, job_dir: Path, params: MandirParameters, inputs: dict) -> None:
        self._update(job_id, status=JobStatus.running, stage="starting")
        try:
            result = run_pipeline(
                front_paths=inputs["fronts"],
                side_path=inputs["side"],
                detail_paths=inputs["details"],
                foreground=self.foreground,
                depth_estimator=self.depth_estimator,
                recognizer=self.recognizer,
                params=params,
                segmenter=self.segmenter,
                settings=self.settings,
                out_dir=job_dir,
                key=job_id,
                artifact_url=lambda name: self.artifact_url(job_id, name),
                on_stage=lambda stage: self._update(job_id, stage=stage),
            )
            self._update(job_id, status=JobStatus.succeeded, stage="done", result=result)
            log.info("job succeeded", extra={"job_id": job_id})
        except Exception as exc:
            log.exception("job failed", extra={"job_id": job_id})
            self._update(job_id, status=JobStatus.failed, error=f"{type(exc).__name__}: {exc}")
        finally:
            for f in job_dir.glob(f"{UPLOAD_PREFIX}*"):
                f.unlink(missing_ok=True)
