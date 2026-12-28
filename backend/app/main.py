from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes import router
from .core.config import Settings, get_settings
from .core.device import default_sam_model
from .core.logging import RequestIdMiddleware, configure_logging
from .pipeline.run import ARTIFACT_MEDIA_TYPES
from .pipeline.background import ForegroundExtractor, SaliencyForeground
from .pipeline.scene import DepthEstimator, OnnxDepth
from .pipeline.segmentation import SamSegmenter, Segmenter
from .design.recognize import ClipRecognizer, Recognizer
from .services.jobs import JobService
from .services.storage import LocalArtifactStore


def create_app(
    settings: Optional[Settings] = None,
    segmenter: Optional[Segmenter] = None,
    foreground: Optional[ForegroundExtractor] = None,
    depth_estimator: Optional[DepthEstimator] = None,
    recognizer: Optional[Recognizer] = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    store = LocalArtifactStore(settings.output_dir, ARTIFACT_MEDIA_TYPES.keys())
    job_service = JobService(
        settings=settings,
        segmenter=segmenter
        or SamSegmenter(settings.sam_model_id or default_sam_model(), grid_points=tuple(settings.sam_grid), min_iou_score=settings.sam_min_iou_score),
        store=store,
        artifact_url=lambda job_id, name: f"/jobs/{job_id}/artifacts/{name}",
        foreground=foreground or (SaliencyForeground(settings.model_dir) if settings.background_removal else None),
        depth_estimator=depth_estimator or (OnnxDepth(settings.model_dir) if settings.depth_estimation else None),
        recognizer=recognizer or (ClipRecognizer(settings.clip_model_id) if settings.recognition else None),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.preload_model:
            job_service.warmup()
        yield
        job_service.shutdown()

    app = FastAPI(
        title="Mandir AI-to-CorelDRAW Production Engine",
        description="SAM segmentation, calibrated contour vectorization, parametric carcass geometry and DXF/CorelDRAW export.",
        version="3.0.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.job_service = job_service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    app.add_middleware(RequestIdMiddleware)
    app.include_router(router)
    return app
