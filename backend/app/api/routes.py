import io
from typing import List, Literal, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, Response
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from ..design import library
from ..pipeline.run import ARTIFACT_MEDIA_TYPES, MAX_DETAIL_PHOTOS, MAX_FRONT_PHOTOS
from ..schemas import (
    DesignState, DesignUpdate, EditablePart, Job, LibraryDesign, JobCreated, MandirParameters, MergeRequest, ModelGeometry, NestingRequest,
    NestingResult, OutlineRequest, PartsUpdate, PointPrompt, ScoreReport, SourceUpdate, SplitRequest, CamRequest, CamResult,
)
from ..services.jobs import JobNotFound, JobNotReady, JobService, NoDesign, NothingSegmented

router = APIRouter()

CHUNK = 1024 * 1024


def _service(request: Request) -> JobService:
    return request.app.state.job_service


async def _read_limited(file: UploadFile, limit: int) -> bytes:
    buf = bytearray()
    while chunk := await file.read(CHUNK):
        buf.extend(chunk)
        if len(buf) > limit:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"Image exceeds {limit // (1024 * 1024)} MB limit")
    return bytes(buf)


def _verify_image(data: bytes) -> None:
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "File is not a valid image")


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/library/designs", response_model=List[LibraryDesign])
def library_designs(role: Literal["back_panel", "jaali_strip", "arch", "border"] = Query("back_panel"),
                    aspect: Optional[float] = Query(None, gt=0.05, lt=20), limit: int = Query(60, ge=1, le=200)) -> List[LibraryDesign]:
    """Workshop designs that can be cut in place of a traced pattern, nearest in proportion to `aspect` first."""
    return [LibraryDesign(id=e.id, role=e.role, source=e.source, aspect=e.aspect, symmetry=e.symmetry)
            for e in library.catalogue(role, aspect, limit)]


@router.get("/library/designs/{design_id:path}/thumbnail", response_class=Response)
def library_thumbnail(design_id: str) -> Response:
    entry = library.get(design_id)
    if entry is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Library design not found")
    return Response(library.thumbnail_svg(entry), media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


@router.post("/jobs", response_model=JobCreated, status_code=status.HTTP_202_ACCEPTED)
async def create_job(
    request: Request,
    file: List[UploadFile] = File(..., description="Front photo(s); several overlapping shots are stitched"),
    side: Optional[UploadFile] = File(None, description="Optional side photo (depth estimate)"),
    details: List[UploadFile] = File([], description="Optional close-ups of jaali/carving"),
    width_mm: float = Form(900.0),
    height_mm: float = Form(1200.0),
    depth_mm: float = Form(450.0),
    material_thickness: float = Form(25.0),
) -> JobCreated:
    settings = request.app.state.settings
    try:
        params = MandirParameters(
            width_mm=width_mm, height_mm=height_mm, depth_mm=depth_mm, material_thickness=material_thickness
        )
    except ValidationError as exc:
        detail = "; ".join(
            (f"{err['loc'][0]}: " if err["loc"] else "") + err["msg"].removeprefix("Value error, ")
            for err in exc.errors()
        )
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail)

    if len(file) > MAX_FRONT_PHOTOS or len(details) > MAX_DETAIL_PHOTOS:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            f"Up to {MAX_FRONT_PHOTOS} front photos and {MAX_DETAIL_PHOTOS} close-ups are supported",
        )

    async def read(upload: UploadFile) -> bytes:
        if upload.content_type not in settings.allowed_content_types:
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                f"Unsupported image type '{upload.content_type}'. Allowed: {', '.join(settings.allowed_content_types)}",
            )
        data = await _read_limited(upload, settings.max_upload_bytes)
        _verify_image(data)
        return data

    fronts = [await read(f) for f in file]
    side_bytes = await read(side) if side is not None and side.filename else None
    detail_bytes = [await read(d) for d in details if d.filename]

    job = _service(request).submit(fronts, params, side_bytes, detail_bytes)
    return JobCreated(id=job.id, status=job.status, status_url=f"/jobs/{job.id}")


@router.get("/jobs/{job_id}", response_model=Job)
def get_job(job_id: str, request: Request) -> Job:
    job = _service(request).get(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    return job


def _job_errors(fn):
    try:
        return fn()
    except JobNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    except JobNotReady:
        raise HTTPException(status.HTTP_409_CONFLICT, "Job has not finished processing")
    except NoDesign:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No parametric design was fitted for this job")
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc))


Units = Literal["in", "mm"]


@router.get("/jobs/{job_id}/design", response_model=DesignState)
def get_design(job_id: str, request: Request) -> DesignState:
    """The parametric design fitted from the photo, with the evidence behind each parameter."""
    return _job_errors(lambda: _service(request).design(job_id))


@router.post("/jobs/{job_id}/design/refit", response_model=Job)
def refit_design(job_id: str, request: Request) -> Job:
    """Fit the design to the photo again with the current pipeline (new revision). Depth placement and a chosen library back
    panel are kept; other manual parameter edits are replaced by the new fit."""
    return _job_errors(lambda: _service(request).refit_design(job_id))


@router.get("/jobs/{job_id}/design/report", response_model=ScoreReport)
def design_report(job_id: str, request: Request) -> ScoreReport:
    """Render-compare score: how closely the saved design matches the photo, and which traced parts it did not use."""
    return _job_errors(lambda: _service(request).design_report(job_id)[0])


@router.get("/jobs/{job_id}/design/report/overlay", response_class=Response)
def design_report_overlay(job_id: str, request: Request) -> Response:
    """The photo with the design (green), unused traced parts (red) and ignored shapes (grey) drawn over it."""
    return Response(_job_errors(lambda: _service(request).design_report(job_id)[1]), media_type="image/jpeg")


@router.put("/jobs/{job_id}/design", response_model=Job)
def update_design(job_id: str, update: DesignUpdate, request: Request) -> Job:
    """Save design parameters; the design then drives the DXF, 3D model, cut list and nesting (new revision)."""
    return _job_errors(lambda: _service(request).update_design(job_id, update.params))


@router.post("/jobs/{job_id}/design/preview", response_class=Response)
def preview_design(job_id: str, update: DesignUpdate, request: Request, units: Units = Query("in")) -> Response:
    """Sheet SVG for unsaved parameters, for live editing. Nothing is saved."""
    _job_errors(lambda: _service(request)._ready_job(job_id))
    return Response(_service(request).preview_design(job_id, update.params, units), media_type="image/svg+xml")


@router.get("/jobs/{job_id}/design/sheet", response_class=Response)
def design_sheet(
    job_id: str, request: Request, units: Units = Query("in"), format: Literal["svg", "dxf"] = Query("svg")
) -> Response:
    """Dimensioned design sheet (front elevation + flat side panels) in inches or millimetres."""
    data = _job_errors(lambda: _service(request).design_sheet(job_id, units, format))
    media = "image/svg+xml" if format == "svg" else "image/vnd.dxf"
    return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="mandir_design_{units}.{format}"'})


@router.put("/jobs/{job_id}/source", response_model=Job)
def set_source(job_id: str, update: SourceUpdate, request: Request) -> Job:
    """Choose what drives the outputs: the parametric design or the traced parts."""
    return _job_errors(lambda: _service(request).set_source(job_id, update.source))


@router.get("/jobs/{job_id}/model", response_model=ModelGeometry)
def get_model(job_id: str, request: Request) -> ModelGeometry:
    """Calibrated geometry of the latest revision, for the dashboard's 2D drawing and 3D preview."""
    return _job_errors(lambda: _service(request).model(job_id))


@router.post("/jobs/{job_id}/nesting", response_model=NestingResult)
def plan_nesting(job_id: str, req: NestingRequest, request: Request) -> NestingResult:
    """Nest cut pieces onto stock sheets, check CNC readiness and estimate cost; writes nested_sheets.dxf."""
    return _job_errors(lambda: _service(request).nesting(job_id, req))


@router.post("/jobs/{job_id}/parts/merge", response_model=EditablePart)
def merge_parts(job_id: str, req: MergeRequest, request: Request) -> EditablePart:
    """Group the given parts into one new part (not saved until PUT /parts)."""
    return _job_errors(lambda: _service(request).merge_parts(job_id, req.parts))


@router.post("/jobs/{job_id}/toolpaths", response_model=CamResult)
def toolpaths(job_id: str, req: CamRequest, request: Request) -> CamResult:
    """Nest, then generate CNC toolpaths and G-code per sheet and tool (gcode.zip with a setup sheet)."""
    return _job_errors(lambda: _service(request).toolpaths(job_id, req))


@router.post("/jobs/{job_id}/parts/split", response_model=List[EditablePart])
def split_part(job_id: str, req: SplitRequest, request: Request) -> List[EditablePart]:
    """Cut a part along a line drawn across it (not saved until PUT /parts)."""
    return _job_errors(lambda: _service(request).split_part(job_id, req.part, req.line_px))


@router.post("/jobs/{job_id}/parts/outline", response_model=EditablePart)
def outline_part(job_id: str, req: OutlineRequest, request: Request) -> EditablePart:
    """Preview the regularized outline of a part, e.g. after changing its shape (not saved)."""
    return _job_errors(lambda: _service(request).outline_part(job_id, req.part))


@router.post("/jobs/{job_id}/parts/segment", response_model=EditablePart)
def segment_part(job_id: str, prompt: PointPrompt, request: Request) -> EditablePart:
    """Outline the part under a click (source-image pixels). Does not modify the job until parts are saved."""
    try:
        return _service(request).segment_point(job_id, prompt.x, prompt.y)
    except JobNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    except JobNotReady:
        raise HTTPException(status.HTTP_409_CONFLICT, "Job has not finished processing")
    except NothingSegmented:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "No part found at that point; try clicking nearer its centre")
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc))


@router.put("/jobs/{job_id}/parts", response_model=Job)
def update_parts(job_id: str, update: PartsUpdate, request: Request) -> Job:
    """Save the corrected part list and regenerate the DXF, macro and preview (new revision)."""
    try:
        return _service(request).update_parts(job_id, update.parts, update.frame_px, update.parameters, update.sync_design)
    except JobNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    except JobNotReady:
        raise HTTPException(status.HTTP_409_CONFLICT, "Job has not finished processing")
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc))


@router.get("/jobs/{job_id}/artifacts/{name}", response_class=FileResponse)
def download_artifact(job_id: str, name: str, request: Request) -> FileResponse:
    path = _service(request).store.resolve(job_id, name)
    if path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Artifact not found")
    return FileResponse(path, media_type=ARTIFACT_MEDIA_TYPES[name], filename=name)
