"""Prepare a PEQ-only, channel-scoped copy/paste handoff for a DSP."""

from __future__ import annotations

from dataclasses import dataclass
import math

from awavesq.core.autoeq import AutoEqFilter, AutoEqResult
from awavesq.domain.dsp import DspEqBand


@dataclass(frozen=True, slots=True)
class DspEqCopyPasteExport:
    """Validated PEQ payload plus a separate headroom advisory."""

    channel_id: str
    filters: tuple[DspEqBand, ...]
    recommended_preamp_db: float
    maximum_filter_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.channel_id, str) or not self.channel_id.strip():
            raise ValueError("DSP EQ export channel_id must be a non-empty string.")
        if not isinstance(self.filters, tuple) or not all(
            isinstance(item, DspEqBand) for item in self.filters
        ):
            raise TypeError("DSP EQ export filters must be a tuple of DspEqBand values.")
        if (
            isinstance(self.maximum_filter_count, bool)
            or not isinstance(self.maximum_filter_count, int)
            or self.maximum_filter_count < 1
        ):
            raise ValueError("DSP EQ maximum filter count must be a positive integer.")
        if len(self.filters) > self.maximum_filter_count:
            raise ValueError(
                f"PEQ export has {len(self.filters)} filters but the selected DSP "
                f"allows only {self.maximum_filter_count}; no filters were omitted."
            )
        if (
            isinstance(self.recommended_preamp_db, bool)
            or not isinstance(self.recommended_preamp_db, (int, float))
            or not math.isfinite(self.recommended_preamp_db)
        ):
            raise ValueError("Recommended preamp must be a finite number.")


class BuildDspEqCopyPasteExport:
    """Convert AutoEQ peaking filters into a PEQ-only export view."""

    def execute(
        self,
        *,
        channel_id: str,
        autoeq: AutoEqResult,
        maximum_filter_count: int = 31,
        sample_rate_hz: int = 48_000,
        minimum_frequency_hz: float = 20.0,
        maximum_frequency_hz: float | None = None,
        minimum_gain_db: float = -24.0,
        maximum_gain_db: float = 24.0,
        minimum_q: float = 0.05,
        maximum_q: float = 50.0,
    ) -> DspEqCopyPasteExport:
        if not isinstance(autoeq, AutoEqResult):
            raise TypeError("autoeq must be an AutoEqResult.")
        if not isinstance(autoeq.filters, tuple) or not all(
            isinstance(item, AutoEqFilter) for item in autoeq.filters
        ):
            raise TypeError("AutoEQ filters must be a tuple of AutoEqFilter values.")
        if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
            raise TypeError("sample_rate_hz must be an integer.")
        if sample_rate_hz < 8_000:
            raise ValueError("sample_rate_hz must be at least 8000 Hz.")
        if (
            isinstance(maximum_filter_count, bool)
            or not isinstance(maximum_filter_count, int)
            or maximum_filter_count < 1
        ):
            raise ValueError("maximum_filter_count must be a positive integer.")
        nyquist_hz = sample_rate_hz / 2.0
        if maximum_frequency_hz is None:
            maximum_frequency_hz = nyquist_hz * (1.0 - 1e-9)
        bounds = (
            minimum_frequency_hz,
            maximum_frequency_hz,
            minimum_gain_db,
            maximum_gain_db,
            minimum_q,
            maximum_q,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in bounds
        ):
            raise ValueError("DSP EQ export limits must be finite numbers.")
        if (
            minimum_frequency_hz <= 0.0
            or maximum_frequency_hz <= minimum_frequency_hz
            or maximum_frequency_hz >= nyquist_hz
            or minimum_gain_db > maximum_gain_db
            or minimum_q <= 0.0
            or maximum_q < minimum_q
        ):
            raise ValueError("DSP EQ export limits are inconsistent or outside Nyquist.")

        if len(autoeq.filters) > maximum_filter_count:
            raise ValueError(
                f"AutoEQ produced {len(autoeq.filters)} filters, exceeding the selected "
                f"DSP limit of {maximum_filter_count}; export is blocked."
            )

        bands: list[DspEqBand] = []
        for index, item in enumerate(autoeq.filters, start=1):
            band = DspEqBand(
                frequency_hz=item.frequency_hz,
                gain_db=item.gain_db,
                q=item.q,
            )
            if not minimum_frequency_hz <= band.frequency_hz <= maximum_frequency_hz:
                raise ValueError(
                    f"PEQ filter {index} frequency {band.frequency_hz:g} Hz is outside "
                    f"the selected DSP range {minimum_frequency_hz:g}.."
                    f"{maximum_frequency_hz:g} Hz."
                )
            if not minimum_gain_db <= band.gain_db <= maximum_gain_db:
                raise ValueError(
                    f"PEQ filter {index} gain {band.gain_db:g} dB is outside "
                    f"the selected DSP range {minimum_gain_db:g}..{maximum_gain_db:g} dB."
                )
            if not minimum_q <= band.q <= maximum_q:
                raise ValueError(
                    f"PEQ filter {index} Q {band.q:g} is outside the selected "
                    f"DSP range {minimum_q:g}..{maximum_q:g}."
                )
            bands.append(band)

        return DspEqCopyPasteExport(
            channel_id=channel_id,
            filters=tuple(bands),
            recommended_preamp_db=autoeq.recommended_preamp_db,
            maximum_filter_count=maximum_filter_count,
        )

    def execute_from_project_result(
        self,
        *,
        channel_id: str,
        project_result: object,
        maximum_filter_count: int = 31,
        sample_rate_hz: int | None = None,
        minimum_frequency_hz: float = 20.0,
        maximum_frequency_hz: float | None = None,
        minimum_gain_db: float = -24.0,
        maximum_gain_db: float = 24.0,
        minimum_q: float = 0.05,
        maximum_q: float = 50.0,
    ) -> DspEqCopyPasteExport:
        """Validate persisted PEQ bands without reconstructing a synthetic AutoEqResult."""
        from awavesq.domain.project import ProjectAutoEqResult

        if not isinstance(project_result, ProjectAutoEqResult):
            raise TypeError("project_result must be a ProjectAutoEqResult.")
        if sample_rate_hz is None:
            sample_rate_hz = project_result.sample_rate_hz
        if sample_rate_hz != project_result.sample_rate_hz:
            raise ValueError("Selected sample rate differs from the stored AutoEQ result.")
        if not isinstance(channel_id, str) or not channel_id.strip():
            raise ValueError("DSP EQ export channel_id must be a non-empty string.")
        if isinstance(maximum_filter_count, bool) or not isinstance(maximum_filter_count, int) or maximum_filter_count < 1:
            raise ValueError("maximum_filter_count must be a positive integer.")
        if len(project_result.filters) > maximum_filter_count:
            raise ValueError(
                f"AutoEQ produced {len(project_result.filters)} filters, exceeding the selected "
                f"DSP limit of {maximum_filter_count}; export is blocked."
            )
        nyquist_hz = sample_rate_hz / 2.0
        if maximum_frequency_hz is None:
            maximum_frequency_hz = nyquist_hz * (1.0 - 1e-9)
        bounds = (minimum_frequency_hz, maximum_frequency_hz, minimum_gain_db,
                  maximum_gain_db, minimum_q, maximum_q)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in bounds):
            raise ValueError("DSP EQ export limits must be finite numbers.")
        if (sample_rate_hz < 8_000 or minimum_frequency_hz <= 0
            or maximum_frequency_hz <= minimum_frequency_hz or maximum_frequency_hz >= nyquist_hz
            or minimum_gain_db > maximum_gain_db or minimum_q <= 0 or maximum_q < minimum_q):
            raise ValueError("DSP EQ export limits are inconsistent or outside Nyquist.")
        for index, band in enumerate(project_result.filters, start=1):
            if not minimum_frequency_hz <= band.frequency_hz <= maximum_frequency_hz:
                raise ValueError(f"PEQ filter {index} frequency is outside the selected DSP range.")
            if not minimum_gain_db <= band.gain_db <= maximum_gain_db:
                raise ValueError(f"PEQ filter {index} gain is outside the selected DSP range.")
            if not minimum_q <= band.q <= maximum_q:
                raise ValueError(f"PEQ filter {index} Q is outside the selected DSP range.")
        return DspEqCopyPasteExport(
            channel_id=channel_id,
            filters=project_result.filters,
            recommended_preamp_db=project_result.recommended_preamp_db,
            maximum_filter_count=maximum_filter_count,
        )
