import os

# Must be set before torch is imported: lets the few ops missing on Apple GPUs (MPS) fall back to CPU instead of failing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
