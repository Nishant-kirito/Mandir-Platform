from functools import lru_cache
from pathlib import Path
from typing import List, Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, overridable via environment variables prefixed with MANDIR_."""

    model_config = SettingsConfigDict(env_prefix="MANDIR_", env_file=".env", extra="ignore", protected_namespaces=())

    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False
    log_level: str = "INFO"

    cors_origins: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    sam_model_id: str = ""  # empty = automatic: sam-vit-huge on a GPU (same speed, finer parts), sam-vit-base on CPU
    background_removal: bool = True
    model_dir: Path = Path.home() / ".cache" / "mandir"  # background-removal ONNX models (auto-downloaded)
    preload_model: bool = True

    output_dir: Path = Path(__file__).resolve().parents[2] / "output"
    max_upload_bytes: int = 15 * 1024 * 1024
    allowed_content_types: List[str] = ["image/jpeg", "image/png", "image/webp"]
    max_image_side_px: int = 2048

    # Point grid (columns, rows) prompted inside the mandir for automatic part detection.
    sam_grid: List[int] = [24, 30]  # points outside the foreground are skipped
    sam_min_iou_score: float = 0.25  # quality floor (predicted IoU × stability); stricter, size-aware bars apply later

    # Parametric design fitted from the photo (depth + structure + motif recognition).
    depth_estimation: bool = True  # Depth Anything V2 Small (ONNX, auto-downloaded to model_dir)
    recognition: bool = True  # CLIP zero-shot motif / pattern recognition
    clip_model_id: str = "openai/clip-vit-large-patch14"
    vlm_inventory: bool = True  # ask a hosted vision-language model for a structural inventory of the photo (needs ANTHROPIC credentials; skipped without)
    vlm_model: str = "claude-opus-5-5"
    default_source: Literal["design", "trace"] = "design"  # what drives the 3D model, cut list and nesting: "design" or "trace"

    max_jaali_paths: int = 2000  # jaali + carving; ornate carved designs easily exceed 500
    min_jaali_area_mm2: float = 20.0

    job_workers: int = 1
    max_jobs_retained: int = 200


@lru_cache
def get_settings() -> Settings:
    return Settings()
