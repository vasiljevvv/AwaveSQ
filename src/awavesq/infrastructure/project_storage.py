"""Infrastructure adapter for the native AwaveSQ project archive."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from awavesq.domain.project import Project
from awavesq.infrastructure.project_archive import load_project, save_project


class ProjectArchiveStorage:
    def save(self, project: Project, arrays: dict[str, np.ndarray], path: Path) -> Path:
        return save_project(project, arrays, path)

    def load(self, path: Path) -> tuple[Project, dict[str, np.ndarray]]:
        return load_project(path)
