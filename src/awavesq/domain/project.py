"""Project aggregate and measurement-record metadata."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import uuid

from awavesq.domain.autoeq import AutoEqSettings
from awavesq.domain.dsp import DspProfile
from awavesq.domain.measurement import MmmSettings, SweepSettings


def _utc_timestamp(value: str, field_name: str) -> datetime:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be an ISO-8601 string.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{field_name} must be a valid ISO-8601 timestamp.") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must include a timezone.")
    return parsed


@dataclass(frozen=True, slots=True)
class ProjectMeasurement:
    measurement_id: str
    name: str
    kind: str
    sample_rate_hz: int
    sample_count: int
    channel_count: int

    def __post_init__(self) -> None:
        try:
            uuid.UUID(self.measurement_id)
        except (ValueError, TypeError, AttributeError) as error:
            raise ValueError("measurement_id must be a UUID.") from error
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Measurement name cannot be empty.")
        if not isinstance(self.kind, str) or self.kind not in {"mmm", "sweep", "response", "impulse", "recording"}:
            raise ValueError("Unsupported measurement kind.")
        for field_name, value, minimum in (
            ("sample_rate_hz", self.sample_rate_hz, 8_000),
            ("sample_count", self.sample_count, 1),
            ("channel_count", self.channel_count, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer.")
            if value < minimum:
                raise ValueError(f"{field_name} must be at least {minimum}.")


@dataclass(frozen=True, slots=True)
class Project:
    name: str
    project_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    modified_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    notes: str = ""
    mmm_settings: MmmSettings = field(default_factory=MmmSettings)
    sweep_settings: SweepSettings = field(default_factory=SweepSettings)
    autoeq_settings: AutoEqSettings = field(default_factory=AutoEqSettings)
    measurements: tuple[ProjectMeasurement, ...] = ()
    dsp_profiles: tuple[DspProfile, ...] = ()
    schema_version: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Project name cannot be empty.")
        try:
            uuid.UUID(self.project_id)
        except (ValueError, TypeError, AttributeError) as error:
            raise ValueError("project_id must be a UUID.") from error
        created = _utc_timestamp(self.created_at, "created_at")
        modified = _utc_timestamp(self.modified_at, "modified_at")
        if modified < created:
            raise ValueError("modified_at cannot be earlier than created_at.")
        if not isinstance(self.notes, str):
            raise TypeError("Project notes must be a string.")
        if isinstance(self.schema_version, bool) or not isinstance(self.schema_version, int):
            raise TypeError("Project schema_version must be an integer.")
        if self.schema_version != 1:
            raise ValueError("Unsupported project schema version.")
        if not isinstance(self.mmm_settings, MmmSettings):
            raise TypeError("mmm_settings must be MmmSettings.")
        if not isinstance(self.sweep_settings, SweepSettings):
            raise TypeError("sweep_settings must be SweepSettings.")
        if not isinstance(self.autoeq_settings, AutoEqSettings):
            raise TypeError("autoeq_settings must be AutoEqSettings.")
        if not isinstance(self.measurements, tuple) or not all(
            isinstance(item, ProjectMeasurement) for item in self.measurements
        ):
            raise TypeError("Project measurements must be a tuple of ProjectMeasurement.")
        ids = [item.measurement_id for item in self.measurements]
        if len(ids) != len(set(ids)):
            raise ValueError("Project measurement IDs must be unique.")
        if not isinstance(self.dsp_profiles, tuple) or not all(
            isinstance(item, DspProfile) for item in self.dsp_profiles
        ):
            raise TypeError("Project DSP profiles must be a tuple of DspProfile.")
