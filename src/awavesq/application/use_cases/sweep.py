"""Typed application boundary for Sweep generation and analysis."""
from __future__ import annotations

import numpy as np

from awavesq.core.sweep import (
    SweepAnalysis,
    SweepStimulus,
    analyze_sweep_recording,
    build_sweep_stimulus,
)


class CreateSweepStimulus:
    """Create the playback signal without coupling the application to audio I/O."""

    def execute(self, sample_rate_hz: int = 48_000, **settings: object) -> SweepStimulus:
        return build_sweep_stimulus(sample_rate=sample_rate_hz, **settings)  # type: ignore[arg-type]


class AnalyzeSweep:
    """Analyze a recorded Sweep using its immutable stimulus metadata."""

    def execute(
        self,
        recording: np.ndarray,
        stimulus: SweepStimulus,
        *,
        max_drift_ppm: float = 5_000.0,
    ) -> SweepAnalysis:
        return analyze_sweep_recording(
            recording,
            stimulus,
            max_drift_ppm=max_drift_ppm,
        )
