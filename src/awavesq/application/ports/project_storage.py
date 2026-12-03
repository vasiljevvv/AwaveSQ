"""Project persistence port."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from awavesq.domain.project import Project


class ProjectStoragePort(Protocol):
    """Storage interface for complete project snapshots."""

    def save(self, project: Project, arrays: dict[str, np.ndarray], path: Path) -> Path:
        ...

    def load(self, path: Path) -> tuple[Project, dict[str, np.ndarray]]:
        ...
