"""Typed, immutable measurement configuration models."""
from __future__ import annotations

"""Typed, immutable measurement configuration models."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MeasurementSettings:
    """Common acquisition settings shared by measurement workflows."""

    sample_rate_hz: int = 48_000
    input_channel: int = 0
    output_channel: int = 0
    signal_level_dbfs: float = -12.0

    def __post_init__(self) -> None:
        if isinstance(self.sample_rate_hz, bool) or not isinstance(self.sample_rate_hz, int):
            raise TypeError("sample_rate_hz must be an integer.")
        if self.sample_rate_hz < 8_000:
            raise ValueError("sample_rate_hz must be at least 8000.")
        for name, value in (("input_channel", self.input_channel), ("output_channel", self.output_channel)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 0:
                raise ValueError(f"{name} must be zero or greater.")
        if not math.isfinite(self.signal_level_dbfs) or not -60.0 <= self.signal_level_dbfs <= -0.1:
            raise ValueError("signal_level_dbfs must be finite and in the range -60.0..-0.1 dBFS.")


@dataclass(frozen=True, slots=True)
class MmmSettings:
    """Settings specific to periodic-noise MMM acquisition and analysis."""

    acquisition: MeasurementSettings = MeasurementSettings()
    duration_seconds: float = 10.0
    segment_length_samples: int = 65_536
    hop_length_samples: int = 4_096
    reference_band_low_hz: float = 500.0
    reference_band_high_hz: float = 1_000.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.duration_seconds) or self.duration_seconds <= 0:
            raise ValueError("duration_seconds must be finite and positive.")
        if isinstance(self.segment_length_samples, bool) or not isinstance(self.segment_length_samples, int):
            raise TypeError("segment_length_samples must be an integer.")
        if self.segment_length_samples < 1_024:
            raise ValueError("segment_length_samples must be at least 1024.")
        if isinstance(self.hop_length_samples, bool) or not isinstance(self.hop_length_samples, int):
            raise TypeError("hop_length_samples must be an integer.")
        if not 1 <= self.hop_length_samples <= self.segment_length_samples:
            raise ValueError("hop_length_samples must be in 1..segment_length_samples.")
        if not all(math.isfinite(value) for value in (self.reference_band_low_hz, self.reference_band_high_hz)):
            raise ValueError("MMM reference band limits must be finite.")
        if not 0 < self.reference_band_low_hz < self.reference_band_high_hz:
            raise ValueError("MMM reference band limits are invalid.")
