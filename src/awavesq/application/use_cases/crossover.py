"""Application use cases for acoustic IIR crossover fitting."""
from __future__ import annotations

import numpy as np

from awavesq.core.crossover import (
    BandpassCrossoverSolution,
    CrossoverSolution,
    synthesize_acoustic_bandpass,
    synthesize_acoustic_crossover,
)


class AnalyzeAcousticCrossover:
    """Fit one acoustic HPF or LPF edge using IIR biquad sections."""

    def execute(
        self,
        frequencies_hz: np.ndarray,
        measured_response_db: np.ndarray,
        sample_rate_hz: float,
        acoustic_frequency_hz: float,
        acoustic_order: int = 4,
        alignment: str = "highpass",
        family: str = "Linkwitz-Riley",
        max_q: float = 15.0,
        fit_band_hz: tuple[float, float] | None = None,
        reference_band_hz: tuple[float, float] | None = None,
    ) -> CrossoverSolution:
        return synthesize_acoustic_crossover(
            frequencies_hz,
            measured_response_db,
            sample_rate_hz,
            acoustic_frequency_hz,
            acoustic_order,
            alignment,
            family,
            max_q,
            fit_band_hz,
            reference_band_hz,
        )


class AnalyzeAcousticBandpass:
    """Jointly fit HPF and LPF edges for one acoustic band using IIR biquads."""

    def execute(
        self,
        frequencies_hz: np.ndarray,
        measured_response_db: np.ndarray,
        sample_rate_hz: float,
        highpass_frequency_hz: float,
        highpass_order: int,
        lowpass_frequency_hz: float,
        lowpass_order: int,
        family: str = "Linkwitz-Riley",
        max_q: float = 15.0,
        fit_band_hz: tuple[float, float] | None = None,
        reference_band_hz: tuple[float, float] | None = None,
    ) -> BandpassCrossoverSolution:
        return synthesize_acoustic_bandpass(
            frequencies_hz,
            measured_response_db,
            sample_rate_hz,
            highpass_frequency_hz,
            highpass_order,
            lowpass_frequency_hz,
            lowpass_order,
            family,
            max_q,
            fit_band_hz,
            reference_band_hz,
        )
