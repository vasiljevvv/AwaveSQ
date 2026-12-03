"""Project aggregate and measurement-record metadata."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from datetime import UTC, datetime
import uuid

from awavesq.domain.autoeq import AutoEqSettings
from awavesq.domain.dsp import DspEqBand, DspProfile
from awavesq.domain.measurement import MmmSettings, SweepSettings


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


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
    timing_reference_id: str | None = None
    timing_session_id: str | None = None

    def __post_init__(self) -> None:
        try:
            uuid.UUID(self.measurement_id)
        except (ValueError, TypeError, AttributeError) as error:
            raise ValueError("measurement_id must be a UUID.") from error
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Measurement name cannot be empty.")
        if not isinstance(self.kind, str) or self.kind not in {"mmm", "sweep", "response", "impulse", "recording", "autoeq_response"}:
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
        for field_name, value in (("timing_reference_id", self.timing_reference_id),
                                  ("timing_session_id", self.timing_session_id)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{field_name} must be a non-empty string when supplied.")
        if (self.timing_reference_id is None) != (self.timing_session_id is None):
            raise ValueError("Timing reference and timing session IDs must be supplied together.")
        if self.kind != "sweep" and (self.timing_reference_id is not None or self.timing_session_id is not None):
            raise ValueError("Timing reference identity is only valid for Sweep measurements.")


@dataclass(frozen=True, slots=True)
class ProjectTargetCurve:
    """UI-independent target curve stored as immutable numeric tuples."""

    target_curve_id: str
    name: str
    frequencies_hz: tuple[float, ...]
    levels_db: tuple[float, ...]

    def __post_init__(self) -> None:
        try:
            uuid.UUID(self.target_curve_id)
        except (ValueError, TypeError, AttributeError) as error:
            raise ValueError("target_curve_id must be a UUID.") from error
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Target curve name cannot be empty.")
        if not isinstance(self.frequencies_hz, tuple) or not isinstance(self.levels_db, tuple):
            raise TypeError("Target curve data must use immutable tuples.")
        if len(self.frequencies_hz) != len(self.levels_db) or len(self.frequencies_hz) < 2:
            raise ValueError("Target curve requires at least two paired points.")
        previous = 0.0
        for frequency in self.frequencies_hz:
            if not _finite_number(frequency) or frequency <= previous:
                raise ValueError("Target frequencies must be finite, positive and strictly increasing.")
            previous = float(frequency)
        for level in self.levels_db:
            if not _finite_number(level) or abs(level) > 100.0:
                raise ValueError("Target levels must be finite and within ±100 dB.")



@dataclass(frozen=True, slots=True)
class ProjectAutoEqResult:
    """Persisted AutoEQ analysis metadata linked to source, target and response data."""

    result_id: str
    name: str
    source_measurement_id: str
    target_curve_id: str
    response_measurement_id: str
    sample_rate_hz: int
    settings: AutoEqSettings
    filters: tuple[DspEqBand, ...]
    initial_rms_error_db: float
    final_rms_error_db: float
    peak_boost_db: float
    recommended_preamp_db: float
    converged: bool
    optimizer_evaluations: int

    def __post_init__(self) -> None:
        for field_name in ("result_id", "source_measurement_id", "target_curve_id", "response_measurement_id"):
            try:
                uuid.UUID(getattr(self, field_name))
            except (ValueError, TypeError, AttributeError) as error:
                raise ValueError(f"{field_name} must be a UUID.") from error
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("AutoEQ result name cannot be empty.")
        if isinstance(self.sample_rate_hz, bool) or not isinstance(self.sample_rate_hz, int):
            raise TypeError("AutoEQ result sample rate must be an integer.")
        if self.sample_rate_hz < 8_000:
            raise ValueError("AutoEQ result sample rate must be at least 8000 Hz.")
        if not isinstance(self.settings, AutoEqSettings):
            raise TypeError("AutoEQ result settings must be AutoEqSettings.")
        if self.settings.sample_rate_hz != self.sample_rate_hz:
            raise ValueError("AutoEQ result settings sample rate is inconsistent.")
        if not isinstance(self.filters, tuple) or not all(isinstance(item, DspEqBand) for item in self.filters):
            raise TypeError("AutoEQ result filters must be a tuple of DspEqBand.")
        if len(self.filters) > 31:
            raise ValueError("AutoEQ result cannot contain more than 31 filters.")
        if any(band.frequency_hz >= self.sample_rate_hz / 2 for band in self.filters):
            raise ValueError("AutoEQ result filter frequencies must be below Nyquist.")
        for field_name in ("initial_rms_error_db", "final_rms_error_db", "peak_boost_db", "recommended_preamp_db"):
            value = getattr(self, field_name)
            if not _finite_number(value):
                raise ValueError(f"{field_name} must be finite.")
        if self.initial_rms_error_db < 0 or self.final_rms_error_db < 0 or self.peak_boost_db < 0:
            raise ValueError("AutoEQ error and peak boost metrics cannot be negative.")
        if not -24.0 <= self.recommended_preamp_db <= 0.0:
            raise ValueError("AutoEQ recommended preamp must be in the range -24..0 dB.")
        if not isinstance(self.converged, bool):
            raise TypeError("AutoEQ converged must be a boolean.")
        if isinstance(self.optimizer_evaluations, bool) or not isinstance(self.optimizer_evaluations, int):
            raise TypeError("AutoEQ optimizer evaluations must be an integer.")
        if self.optimizer_evaluations < 0:
            raise ValueError("AutoEQ optimizer evaluations cannot be negative.")


@dataclass(frozen=True, slots=True)
class Project:
    name: str
    project_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    modified_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    notes: str = ""
    mmm_settings: MmmSettings = field(default_factory=MmmSettings)
    sweep_settings: SweepSettings = field(default_factory=SweepSettings)
    autoeq_settings: AutoEqSettings = field(default_factory=AutoEqSettings)
    measurements: tuple[ProjectMeasurement, ...] = ()
    dsp_profiles: tuple[DspProfile, ...] = ()
    target_curves: tuple[ProjectTargetCurve, ...] = ()
    autoeq_results: tuple[ProjectAutoEqResult, ...] = ()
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
        if not isinstance(self.target_curves, tuple) or not all(
            isinstance(item, ProjectTargetCurve) for item in self.target_curves
        ):
            raise TypeError("Project target_curves must be a tuple of ProjectTargetCurve.")
        target_ids = [item.target_curve_id for item in self.target_curves]
        if len(target_ids) != len(set(target_ids)):
            raise ValueError("Project target curve IDs must be unique.")
        if not isinstance(self.autoeq_results, tuple) or not all(
            isinstance(item, ProjectAutoEqResult) for item in self.autoeq_results
        ):
            raise TypeError("Project autoeq_results must be a tuple of ProjectAutoEqResult.")
        result_ids = [item.result_id for item in self.autoeq_results]
        if len(result_ids) != len(set(result_ids)):
            raise ValueError("Project AutoEQ result IDs must be unique.")
        measurement_by_id = {item.measurement_id: item for item in self.measurements}
        target_id_set = set(target_ids)
        for result in self.autoeq_results:
            if result.source_measurement_id not in measurement_by_id:
                raise ValueError("AutoEQ result references a missing source measurement.")
            if result.target_curve_id not in target_id_set:
                raise ValueError("AutoEQ result references a missing target curve.")
            response = measurement_by_id.get(result.response_measurement_id)
            if response is None or response.kind != "autoeq_response":
                raise ValueError("AutoEQ result references a missing response measurement.")
            if response.channel_count != 5 or response.sample_rate_hz != result.sample_rate_hz:
                raise ValueError("AutoEQ response measurement metadata is inconsistent.")
