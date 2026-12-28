"""A vision-language reading of the photo: what the mandir is made of, as a prior that the geometric fit is checked against.

The geometric fit measures edges, depth and symmetry. It is precise where a mandir has long clean edges and blind where it
does not: an ornate carved crown has none, so the fit returned no canopy, no crown and five drawers for a mandir with one.
A vision-language model reads the same photo the way a person does ("carved arch crown, pierced valance, two fluted
pillars, one drawer") and cannot measure, but it counts and names reliably. This module asks it for a structured
inventory and reconciles it with the fit: counts and presence only, never geometry.

The photo is sent to the Anthropic API (the only thing sent is the image). Without credentials, or on any failure, every
function here returns None and the design is fitted exactly as before."""
import hashlib
import json
import logging
from pathlib import Path
from typing import List, Literal, Optional, Tuple

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..schemas import DesignParams, FitEvidence

log = logging.getLogger(__name__)

MODEL = "claude-opus-5-5"
MAX_SIDE_PX = 1568          # larger images are downscaled by the API anyway
CACHE_NAME = "inventory.json"


class FigureCount(BaseModel):
    kind: Literal["elephant", "peacock", "deity", "bell", "lamp", "kalash", "other"]
    count: int = Field(ge=0, le=40)


class StructureInventory(BaseModel):
    style: Literal["open_shrine", "cabinet", "wall_unit"] = Field(description="open_shrine: open front with pillars; cabinet: doors; wall_unit: side shelves")
    pillars: int = Field(ge=0, le=12, description="Visible pillars or columns, counting each one")
    drawers_across: int = Field(ge=0, le=8, description="Drawer fronts side by side in the base (0 if no drawers)")
    drawers_down: int = Field(ge=0, le=6, description="Rows of drawers, stacked vertically (0 if no drawers). Steps or a raised platform are not drawers")
    has_canopy: bool = Field(description="A roof slab or cornice band above the pillars")
    has_crown: bool = Field(description="A decorative arch, dome or carved crown rising above the canopy")
    crown_is_pierced: bool = Field(description="True when you can see through the crown's scrollwork (jaali); false when it is solid relief")
    has_valance_jaali: bool = Field(description="A pierced or lace-like band hanging below the canopy, inside the pillars")
    back_panel: Literal["plain", "jaali", "mandala_or_medallion", "single_artwork", "other"] = Field(
        description="single_artwork: one large motif such as a peacock feather")
    back_artwork: str = Field(description="One short phrase describing the back-panel motif, or 'none'")
    figures: List[FigureCount] = Field(description="Three-dimensional figures or fittings standing on or beside the mandir")
    lettering_text: str = Field(description="Any text carved or applied (transliterate Devanagari if you can read it), or 'none'")
    notes: str = Field(description="Anything unusual about the structure, in one sentence")


PROMPT = (
    "This is a photo of a puja mandir (a home temple), made of marble or Corian, that a workshop will reproduce with a CNC "
    "router. Inventory its structure so the workshop can check a measured reading against yours. Count carefully, name what is "
    "actually visible, and answer 'none' or 0 rather than guessing. Do not describe deities as parts to build."
)


def _encode(image_rgb: np.ndarray) -> bytes:
    h, w = image_rgb.shape[:2]
    s = min(1.0, MAX_SIDE_PX / max(h, w))
    img = cv2.resize(image_rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else image_rgb
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("could not encode the photo")
    return buf.tobytes()


def read_inventory(image_rgb: np.ndarray, out_dir: Optional[Path] = None, client=None, model: str = MODEL) -> Optional[StructureInventory]:
    """The vision-language inventory of the photo, or None when unavailable. Cached next to the job so a re-fit never calls twice."""
    data = _encode(image_rgb)
    digest = hashlib.sha256(data).hexdigest()[:16]
    cache = out_dir / CACHE_NAME if out_dir is not None else None
    if cache is not None and cache.exists():
        try:
            cached = json.loads(cache.read_text())
            if cached.get("photo") == digest:
                return StructureInventory.model_validate(cached["inventory"])
        except Exception:  # noqa: BLE001  (a corrupt cache is just a miss)
            pass
    try:
        import base64

        import anthropic

        client = client or anthropic.Anthropic()
        response = client.messages.parse(
            model=model,
            max_tokens=4000,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(data).decode()}},
                {"type": "text", "text": PROMPT},
            ]}],
            output_format=StructureInventory,
        )
        if getattr(response, "stop_reason", None) == "refusal" or response.parsed_output is None:
            log.warning("vision inventory declined or empty (stop_reason=%s)", getattr(response, "stop_reason", None))
            return None
        inventory = response.parsed_output
    except Exception as exc:  # noqa: BLE001  (no credentials, network, rate limit...: the fit stands on its own)
        log.warning("vision inventory unavailable (%s: %s); fitting from geometry only", type(exc).__name__, str(exc)[:160])
        return None
    if cache is not None:
        try:
            cache.write_text(json.dumps({"photo": digest, "inventory": inventory.model_dump()}))
        except OSError:
            pass
    return inventory


def reconcile(params: DesignParams, inv: StructureInventory) -> Tuple[DesignParams, List[FitEvidence]]:
    """Check the geometric fit against the inventory. Counts the model reads reliably (drawers) replace the fit's when they
    disagree; everything else is recorded as evidence and, where it contradicts the fit, as a warning-level row. Geometry is
    never taken from the inventory."""
    ev: List[FitEvidence] = []
    update: dict = {}
    src = "vision reading"

    if inv.drawers_across != params.drawers_across or (inv.drawers_down or 1) != params.drawers_down:
        down = max(1, inv.drawers_down)
        ev.append(FitEvidence(name="drawers (vision vs fit)",
                              value=f"vision {inv.drawers_across} across × {inv.drawers_down} down; fit {params.drawers_across} × {params.drawers_down}: used vision",
                              confidence=0.75, source=src))
        update.update(drawers_across=inv.drawers_across, drawers_down=down)
    ev.append(FitEvidence(name="vision: structure",
                          value=f"{inv.style.replace('_', ' ')}, {inv.pillars} pillar(s), canopy {'yes' if inv.has_canopy else 'no'}, "
                                f"crown {'pierced' if inv.has_crown and inv.crown_is_pierced else 'solid' if inv.has_crown else 'none'}, "
                                f"valance jaali {'yes' if inv.has_valance_jaali else 'no'}", confidence=0.7, source=src))
    ev.append(FitEvidence(name="vision: back panel", value=f"{inv.back_panel.replace('_', ' ')} ({inv.back_artwork})", confidence=0.7, source=src))
    if inv.figures:
        ev.append(FitEvidence(name="vision: figures", value=", ".join(f"{f.count} {f.kind}" for f in inv.figures if f.count), confidence=0.7, source=src))
    if inv.lettering_text.strip().lower() not in ("", "none"):
        ev.append(FitEvidence(name="vision: lettering", value=inv.lettering_text.strip()[:120], confidence=0.5, source=src))
    if inv.has_crown and not (params.canopy_mm or params.crown_tiers or params.shikhar != "none"):
        ev.append(FitEvidence(name="crown (vision vs fit)", value="vision sees a crown the geometric fit did not: crown space is taken from the traced pillar tops",
                              confidence=0.7, source=src))
    from .sync import apply_valid

    return (apply_valid(params, update)[0] if update else params), ev
