"""Application use cases for saving and loading project snapshots."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from awavesq.application.ports.project_storage import ProjectStoragePort
from awavesq.domain.project import Project


class SaveProject:
    def __init__(self, storage: ProjectStoragePort) -> None:
        self._storage = storage

    def execute(
        self, project: Project, measurement_arrays: dict[str, np.ndarray], path: str | Path
    ) -> Path:
        return self._storage.save(project, measurement_arrays, Path(path))


class LoadProject:
    def __init__(self, storage: ProjectStoragePort) -> None:
        self._storage = storage

    def execute(self, path: str | Path) -> tuple[Project, dict[str, np.ndarray]]:
        return self._storage.load(Path(path))
