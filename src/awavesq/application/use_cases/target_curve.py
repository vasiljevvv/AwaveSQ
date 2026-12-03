"""Application use case for attaching a core target curve to a project."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import uuid

from awavesq.core.target_curves import TargetCurve
from awavesq.domain.project import Project, ProjectTargetCurve


class StoreTargetCurve:
    """Convert a numerical target curve into a persistent project value."""

    def execute(self, project: Project, target: TargetCurve) -> Project:
        if not isinstance(project, Project):
            raise TypeError("project must be a Project.")
        if not isinstance(target, TargetCurve):
            raise TypeError("target must be a TargetCurve.")
        saved_curve = ProjectTargetCurve(
            target_curve_id=str(uuid.uuid4()),
            name=target.name,
            frequencies_hz=tuple(float(value) for value in target.frequencies_hz),
            levels_db=tuple(float(value) for value in target.levels_db),
        )
        previous_modified = datetime.fromisoformat(project.modified_at.replace("Z", "+00:00"))
        modified = max(datetime.now(timezone.utc), previous_modified)
        return replace(
            project,
            modified_at=modified.isoformat(),
            target_curves=project.target_curves + (saved_curve,),
        )
