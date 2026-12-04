"""Typed application boundary for Sweep generation and analysis."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from awavesq.core.calibration import CalibrationCurve

from awavesq.core.sweep import (
    SweepAnalysis,
    SweepStimulus,
    analyze_sweep_recording,
    build_sweep_stimulus,
)
from awavesq.domain.measurement import SweepSettings


def apply_microphone_calibration(
    analysis: SweepAnalysis,
    calibration: CalibrationCurve,
) -> SweepAnalysis:
    """Correct Sweep magnitude only; microphone phase calibration is not inferred."""
    correction = calibration.correction_at(analysis.frequencies_hz)
    valid = np.isfinite(correction) & np.isfinite(analysis.magnitude_db)
    # Calibration must never promote bins rejected by the original Sweep
    # analysis (for example, bins below the noise floor or outside excitation).
    if analysis.magnitude_valid_mask is not None:
        valid &= analysis.magnitude_valid_mask
    calibrated_magnitude = np.full(analysis.magnitude_db.shape, np.nan, dtype=np.float64)
    calibrated_magnitude[valid] = analysis.magnitude_db[valid] + correction[valid]
    return replace(
        analysis,
        magnitude_db=calibrated_magnitude,
        magnitude_valid_mask=valid,
        calibration_source=calibration.source or "selected microphone calibration",
    )


class CreateSweepStimulus:
    """Create the playback signal without coupling the application to audio I/O."""

    def execute(self, settings: SweepSettings) -> SweepStimulus:
        return build_sweep_stimulus(
            sample_rate=settings.sample_rate_hz,
            sweep_duration_seconds=settings.duration_seconds,
            start_frequency_hz=settings.start_frequency_hz,
            end_frequency_hz=settings.end_frequency_hz,
            sweep_level_dbfs=settings.sweep_level_dbfs,
            marker_duration_seconds=settings.marker_duration_seconds,
            marker_start_hz=settings.marker_start_hz,
            marker_end_hz=settings.marker_end_hz,
            marker_level_dbfs=settings.marker_level_dbfs,
            guard_seconds=settings.guard_seconds,
            tail_seconds=settings.tail_seconds,
            sweep_channel=settings.sweep_channel,
        )


class AnalyzeSweep:
    """Analyze a recorded Sweep using its immutable stimulus metadata."""

    def execute(
        self,
        recording: np.ndarray,
        stimulus: SweepStimulus,
        *,
        max_drift_ppm: float = 5_000.0,
        min_marker_correlation: float = 0.2,
        timing_reference_id: str | None = None,
        timing_session_id: str | None = None,
        arrival_search_window_ms: float = 50.0,
        calibration: CalibrationCurve | None = None,
    ) -> SweepAnalysis:
        analysis = analyze_sweep_recording(
            recording,
            stimulus,
            max_drift_ppm=max_drift_ppm,
            min_marker_correlation=min_marker_correlation,
            timing_reference_id=timing_reference_id,
            timing_session_id=timing_session_id,
            arrival_search_window_ms=arrival_search_window_ms,
        )
        if calibration is None:
            return analysis
        return apply_microphone_calibration(analysis, calibration)
