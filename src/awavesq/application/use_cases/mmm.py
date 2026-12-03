"""Typed application boundary for MMM analysis."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from awavesq.core.calibration import CalibrationCurve
from awavesq.core.mmm import analyze_mmm_quality, analyze_mmm_recording
from awavesq.domain.measurement import MmmSettings


@dataclass(frozen=True, slots=True)
class MmmAnalysisResult:
    frequencies_hz: np.ndarray
    valid_mask: np.ndarray
    resolution_confidence: np.ndarray
    raw_response_db: np.ndarray
    normalized_response_db: np.ndarray
    segments_averaged: int
    normalization_band_hz: tuple[float, float]
    temporal_coherence: np.ndarray
    input_clipped_fraction: float
    reference_clipped_fraction: float
    quality_fft_bin_spacing_hz: float
    response_fft_bin_spacing_hz: float
    resolution_limited_below_hz: float

    def __post_init__(self) -> None:
        for name in ("frequencies_hz", "raw_response_db", "normalized_response_db", "temporal_coherence"):
            values = np.array(getattr(self, name), dtype=np.float64, copy=True)
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        mask = np.array(self.valid_mask, dtype=bool, copy=True)
        if mask.shape != self.frequencies_hz.shape:
            raise ValueError("MMM validity mask must match the frequency axis.")
        mask.setflags(write=False)
        object.__setattr__(self, "valid_mask", mask)
        resolution = np.array(self.resolution_confidence, dtype=np.float64, copy=True)
        if (
            resolution.shape != self.frequencies_hz.shape
            or not np.all(np.isfinite(resolution))
            or np.any(resolution < 0.0)
            or np.any(resolution > 1.0)
        ):
            raise ValueError("MMM resolution confidence must match the frequency axis and be in 0..1.")
        resolution.setflags(write=False)
        object.__setattr__(self, "resolution_confidence", resolution)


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
        quality = analyze_mmm_quality(
            measured_signal,
            output_reference,
            settings.acquisition.sample_rate_hz,
            coherence_window_samples=min(settings.segment_length_samples, 16_384),
        )
        if not np.array_equal(frequencies, quality.frequencies_hz):
            coherence = np.interp(
                np.log(frequencies), np.log(quality.frequencies_hz),
                quality.temporal_coherence,
            )
        else:
            coherence = quality.temporal_coherence
        return MmmAnalysisResult(
            frequencies_hz=frequencies,
            valid_mask=np.isfinite(raw),
            resolution_confidence=np.clip(
                frequencies
                * (2.0 ** (1.0 / 96.0) - 2.0 ** (-1.0 / 96.0))
                / (settings.acquisition.sample_rate_hz / settings.segment_length_samples),
                0.0,
                1.0,
            ),
            raw_response_db=raw,
            normalized_response_db=normalized,
            segments_averaged=segments,
            normalization_band_hz=(
                settings.reference_band_low_hz,
                settings.reference_band_high_hz,
            ),
            temporal_coherence=coherence,
            input_clipped_fraction=quality.input_clipped_fraction,
            reference_clipped_fraction=quality.reference_clipped_fraction,
            quality_fft_bin_spacing_hz=quality.fft_bin_spacing_hz,
            response_fft_bin_spacing_hz=(
                settings.acquisition.sample_rate_hz / settings.segment_length_samples
            ),
            resolution_limited_below_hz=(
                (settings.acquisition.sample_rate_hz / settings.segment_length_samples)
                / (2.0 ** (1.0 / 96.0) - 2.0 ** (-1.0 / 96.0))
            ),
        )
