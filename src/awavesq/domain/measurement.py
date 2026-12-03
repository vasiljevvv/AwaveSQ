"""Typed measurement configuration models.

All frequency, time and level values carry explicit units in their field names.
The domain layer intentionally depends only on the Python standard library.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MeasurementSettings:
    """Common acquisition settings shared by measurement workflows."""

    sample_rate_hz: int = 48_000
    input_channel: int = 0
    output_channel: int = 0
    signal_level_dbfs: float = -12.0

    def __post_init__(self) -> None:
        if self.sample_rate_hz < 8_000:
            raise ValueError("sample_rate_hz must be at least 8000.")
        if self.input_channel < 0 or self.output_channel < 0:
            raise ValueError("Audio channel indices must be zero or greater.")
        if not -60.0 <= self.signal_level_dbfs <= -0.1:
            raise ValueError("signal_level_dbfs must be in the range -60.0..-0.1 dBFS.")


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
        if self.duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive.")
        if self.segment_length_samples < 1_024:
            raise ValueError("segment_length_samples must be at least 1024.")
        if not 1 <= self.hop_length_samples <= self.segment_length_samples:
            raise ValueError("hop_length_samples must be in 1..segment_length_samples.")
        if not 0 < self.reference_band_low_hz < self.reference_band_high_hz:
            raise ValueError("MMM reference band limits are invalid.")
