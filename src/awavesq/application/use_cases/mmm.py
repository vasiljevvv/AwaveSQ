"""Typed application boundary for MMM analysis."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from awavesq.core.calibration import CalibrationCurve
from awavesq.core.mmm import analyze_mmm_recording
from awavesq.domain.measurement import MmmSettings


@dataclass(frozen=True, slots=True)
class MmmAnalysisResult:
    frequencies_hz: np.ndarray
    raw_response_db: np.ndarray
    normalized_response_db: np.ndarray
    segments_averaged: int
    normalization_band_hz: tuple[float, float]


class AnalyzeMmm:
    """Coordinate validated settings and the pure MMM calculation."""

    def execute(
        self,
        measured_signal: np.ndarray,
        output_reference: np.ndarray,
        settings: MmmSettings,
        calibration: CalibrationCurve | None = None,
    ) -> MmmAnalysisResult:
        frequencies, raw, normalized, segments = analyze_mmm_recording(
            measured_signal,
            output_reference,
            settings.acquisition.sample_rate_hz,
            calibration=calibration,
            segment_length=settings.segment_length_samples,
            hop_length=settings.hop_length_samples,
            reference_band_hz=(
                settings.reference_band_low_hz,
                settings.reference_band_high_hz,
            ),
        )
        return MmmAnalysisResult(
            frequencies_hz=frequencies,
            raw_response_db=raw,
            normalized_response_db=normalized,
            segments_averaged=segments,
            normalization_band_hz=(
                settings.reference_band_low_hz,
                settings.reference_band_high_hz,
            ),
        )
