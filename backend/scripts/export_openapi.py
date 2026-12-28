"""Write the API's OpenAPI spec to backend/openapi.json (consumed by `npm run gen:api` in the frontend)."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    spec = create_app(Settings(preload_model=False, output_dir=Path(tmp))).openapi()
(ROOT / "openapi.json").write_text(json.dumps(spec, indent=2) + "\n")
print(f"wrote {ROOT / 'openapi.json'}")
