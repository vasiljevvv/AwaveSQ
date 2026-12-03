"""Read-only AI tools for project-level context."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

from awavesq.application.agent.tool_registry import ApplicationTool
from awavesq.application.ports.project_context import ProjectContextPort
from awavesq.domain.project import Project


def create_project_summary_tool(
    project_context: ProjectContextPort,
) -> ApplicationTool:
    """Create a local-only tool that returns metadata, never measurement arrays."""

    async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
        project = await project_context.get_active_project()
        if project is None:
            return {"available": False, "reason": "no_active_project"}
        if not isinstance(project, Project):
            raise TypeError("Project context port must return Project or None.")
        return {"available": True, "project": _project_summary(project)}

    return ApplicationTool(
        name="get_project_summary",
        description=(
            "Read a compact summary of the active AwaveSQ project, its measurement "
            "metadata, DSP profiles, target curves, and AutoEQ results. Does not "
            "return raw measurement arrays or project notes."
        ),
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        mutating=False,
        handler=handler,
        local_only=True,
    )


def _project_summary(project: Project) -> dict[str, object]:
    measurement_counts = Counter(item.kind for item in project.measurements)
    return {
        "name": project.name,
        "project_id": project.project_id,
        "created_at": project.created_at,
        "modified_at": project.modified_at,
        "schema_version": project.schema_version,
        "measurement_counts": dict(sorted(measurement_counts.items())),
        "measurements": [
            {
                "measurement_id": item.measurement_id,
                "name": item.name,
                "kind": item.kind,
                "sample_rate_hz": item.sample_rate_hz,
                "sample_count": item.sample_count,
                "channel_count": item.channel_count,
            }
            for item in project.measurements
        ],
        "dsp_profiles": [
            {
                "name": profile.name,
                "sample_rate_hz": profile.sample_rate_hz,
                "channel_count": len(profile.channels),
                "channels": [
                    {
                        "channel_id": channel.channel_id,
                        "preamp_db": channel.preamp_db,
                        "delay_ms": channel.delay_ms,
                        "polarity_inverted": channel.polarity_inverted,
                        "phase_rotation_deg": channel.phase_rotation_deg,
                        "peq_count": len(channel.eq_bands),
                        "shelf_count": len(channel.shelf_bands),
                        "all_pass_count": len(channel.all_pass_bands),
                    }
                    for channel in profile.channels
                ],
            }
            for profile in project.dsp_profiles
        ],
        "target_curves": [
            {
                "target_curve_id": curve.target_curve_id,
                "name": curve.name,
                "point_count": len(curve.frequencies_hz),
                "frequency_range_hz": [
                    curve.frequencies_hz[0],
                    curve.frequencies_hz[-1],
                ],
                "level_range_db": [
                    min(curve.levels_db),
                    max(curve.levels_db),
                ],
            }
            for curve in project.target_curves
        ],
        "autoeq_results": [
            {
                "result_id": result.result_id,
                "name": result.name,
                "source_measurement_id": result.source_measurement_id,
                "target_curve_id": result.target_curve_id,
                "response_measurement_id": result.response_measurement_id,
                "sample_rate_hz": result.sample_rate_hz,
                "filter_count": len(result.filters),
                "initial_rms_error_db": result.initial_rms_error_db,
                "final_rms_error_db": result.final_rms_error_db,
                "peak_boost_db": result.peak_boost_db,
                "recommended_preamp_db": result.recommended_preamp_db,
                "converged": result.converged,
                "optimizer_evaluations": result.optimizer_evaluations,
            }
            for result in project.autoeq_results
        ],
    }
