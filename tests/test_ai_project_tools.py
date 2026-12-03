from __future__ import annotations

import asyncio
from collections.abc import Mapping
from uuid import uuid4

from awavesq.application.agent.project_tools import create_project_summary_tool
from awavesq.application.agent.tool_registry import ToolRegistry
from awavesq.domain.dsp import (
    DspAllPassBand,
    DspChannelConfig,
    DspEqBand,
    DspProfile,
    DspShelfBand,
)
from awavesq.domain.project import Project, ProjectMeasurement, ProjectTargetCurve
from awavesq.application.ports.ai_model import ModelBackend
from awavesq.application.agent.policy import AgentMode


class StaticProjectContext:
    def __init__(self, project: Project | None) -> None:
        self.project = project

    async def get_active_project(self) -> Project | None:
        return self.project


def _sample_project() -> Project:
    measurement = ProjectMeasurement(
        measurement_id=str(uuid4()),
        name="Front left MMM",
        kind="mmm",
        sample_rate_hz=48_000,
        sample_count=480_000,
        channel_count=1,
    )
    channel = DspChannelConfig(
        channel_id="front_left",
        preamp_db=-2.0,
        delay_ms=4.1,
        polarity_inverted=False,
        eq_bands=(DspEqBand(1_000.0, -2.0, 1.2),),
        shelf_bands=(DspShelfBand("high_shelf", 10_000.0, 1.5),),
        all_pass_bands=(DspAllPassBand(700.0, 0.7),),
        phase_rotation_deg=90.0,
    )
    profile = DspProfile(
        name="Daily SQ",
        sample_rate_hz=48_000,
        channels=(channel,),
    )
    target = ProjectTargetCurve(
        target_curve_id=str(uuid4()),
        name="Vocal + Air",
        frequencies_hz=(20.0, 100.0, 1_000.0, 20_000.0),
        levels_db=(100.0, 90.0, 85.0, 88.0),
    )
    return Project(
        name="UNI-S SQ",
        notes="Private notes must not be sent to the assistant.",
        measurements=(measurement,),
        dsp_profiles=(profile,),
        target_curves=(target,),
    )


def test_project_summary_tool_returns_metadata_without_private_notes_or_arrays() -> None:
    async def scenario() -> None:
        project = _sample_project()
        tool = create_project_summary_tool(StaticProjectContext(project))
        registry = ToolRegistry()
        registry.register(tool)

        result = await tool.handler({})
        assert result["available"] is True
        summary = result["project"]
        assert isinstance(summary, Mapping)
        assert summary["name"] == "UNI-S SQ"
        assert summary["measurement_counts"] == {"mmm": 1}
        assert summary["measurements"][0]["sample_rate_hz"] == 48_000
        assert summary["dsp_profiles"][0]["channels"][0] == {
            "channel_id": "front_left",
            "preamp_db": -2.0,
            "delay_ms": 4.1,
            "polarity_inverted": False,
            "phase_rotation_deg": 90.0,
            "peq_count": 1,
            "shelf_count": 1,
            "all_pass_count": 1,
        }
        assert summary["target_curves"][0]["point_count"] == 4
        assert "notes" not in summary
        assert "measurement_arrays" not in summary
        assert tool.local_only is True
        assert registry.model_tools(backend=ModelBackend.LOCAL, mode=AgentMode.OBSERVER)[0].requires_local is True

    asyncio.run(scenario())


def test_project_summary_tool_reports_missing_active_project() -> None:
    async def scenario() -> None:
        tool = create_project_summary_tool(StaticProjectContext(None))
        result = await tool.handler({})
        assert result == {"available": False, "reason": "no_active_project"}

    asyncio.run(scenario())
