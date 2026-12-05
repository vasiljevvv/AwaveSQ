"""Read-only access to the currently selected AwaveSQ project."""
from __future__ import annotations

from typing import Protocol

from awavesq.domain.project import Project


class ProjectContextPort(Protocol):
    """Application-facing provider of the active in-memory project."""

    async def get_active_project(self) -> Project | None:
        """Return the active project, or None when no project is open."""
        ...
