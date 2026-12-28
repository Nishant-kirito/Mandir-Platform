"""Pick the fastest torch device: CUDA, then Apple's GPU (MPS), then CPU. MANDIR_DEVICE overrides (e.g. "cpu")."""
import os

# A few ops (e.g. SAM's relative-position interpolation) are missing on MPS; let them fall back to CPU instead of failing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def torch_device() -> str:
    import torch

    forced = os.environ.get("MANDIR_DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_sam_model() -> str:
    """The biggest SAM costs about the same as the smallest on a GPU but is far too slow on CPU."""
    return "facebook/sam-vit-base" if torch_device() == "cpu" else "facebook/sam-vit-huge"
