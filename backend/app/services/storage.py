import shutil
import uuid
from pathlib import Path
from typing import Iterable, Protocol


class ArtifactStore(Protocol):
    def job_dir(self, job_id: str) -> Path: ...

    def resolve(self, job_id: str, name: str) -> Path | None: ...

    def delete(self, job_id: str) -> None: ...


class LocalArtifactStore:
    """Stores each job's files under <root>/jobs/<uuid>/. Only whitelisted artifact names can be served."""

    def __init__(self, root: Path, allowed_names: Iterable[str]):
        self.root = (root / "jobs").resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.allowed_names = frozenset(allowed_names)

    @staticmethod
    def _valid_job_id(job_id: str) -> bool:
        try:
            return str(uuid.UUID(job_id)) == job_id
        except ValueError:
            return False

    def job_dir(self, job_id: str) -> Path:
        if not self._valid_job_id(job_id):
            raise ValueError("invalid job id")
        path = self.root / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def resolve(self, job_id: str, name: str) -> Path | None:
        if not self._valid_job_id(job_id) or name not in self.allowed_names:
            return None
        path = (self.root / job_id / name).resolve()
        if path.parent != self.root / job_id or not path.is_file():
            return None
        return path

    def delete(self, job_id: str) -> None:
        if self._valid_job_id(job_id):
            shutil.rmtree(self.root / job_id, ignore_errors=True)
