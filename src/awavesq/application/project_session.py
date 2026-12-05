"""Thread-safe in-memory active project context shared by UI and use cases."""
from __future__ import annotations

from threading import RLock

from awavesq.domain.project import Project


class ActiveProjectSession:
    """Expose the current immutable Project snapshot through an application port.

    Project metadata is immutable. Replacing the active project is atomic, so
    background assistant tasks cannot observe a partially updated project.
    Measurement arrays remain owned by the project/session storage workflow.
    """

    def __init__(self, project: Project | None = None) -> None:
        if project is not None and not isinstance(project, Project):
            raise TypeError("project must be a Project or None.")
        self._project = project
        self._lock = RLock()

    def set_active_project(self, project: Project | None) -> None:
        if project is not None and not isinstance(project, Project):
            raise TypeError("project must be a Project or None.")
        with self._lock:
            self._project = project

    async def get_active_project(self) -> Project | None:
        with self._lock:
            return self._project
