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
        if not math.isfinite(self.signal_level_dbfs) or not -30.0 <= self.signal_level_dbfs <= -0.1:
            raise ValueError("signal_level_dbfs must be finite and in the range -30.0..-0.1 dBFS.")


@dataclass(frozen=True, slots=True)
class MmmSettings:
    """Settings specific to periodic-noise MMM acquisition and analysis."""

    acquisition: MeasurementSettings = MeasurementSettings()
    duration_seconds: float = 10.0
    segment_length_samples: int = 65_536
    hop_length_samples: int = 4_096
    window_type: str = "rectangular"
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
        if self.window_type not in ("rectangular", "hann"):
            raise ValueError("MMM window_type must be 'rectangular' or 'hann'.")
        if not all(math.isfinite(value) for value in (self.reference_band_low_hz, self.reference_band_high_hz)):
            raise ValueError("MMM reference band limits must be finite.")
        if not 0 < self.reference_band_low_hz < self.reference_band_high_hz:
            raise ValueError("MMM reference band limits are invalid.")


@dataclass(frozen=True, slots=True)
class SweepSettings:
    """Validated stimulus settings for dual-channel acoustic Sweep."""

    sample_rate_hz: int = 48_000
    duration_seconds: float = 5.0
    start_frequency_hz: float = 20.0
    end_frequency_hz: float = 20_000.0
    sweep_level_dbfs: float = -12.0
    marker_duration_seconds: float = 0.025
    marker_start_hz: float = 1_500.0
    marker_end_hz: float = 12_000.0
    marker_level_dbfs: float = -18.0
    guard_seconds: float = 0.20
    tail_seconds: float = 1.0
    sweep_channel: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.sample_rate_hz, bool) or not isinstance(self.sample_rate_hz, int):
            raise TypeError("sample_rate_hz must be an integer.")
        if self.sample_rate_hz < 8_000:
            raise ValueError("sample_rate_hz must be at least 8000.")
        if isinstance(self.sweep_channel, bool) or not isinstance(self.sweep_channel, int):
            raise TypeError("sweep_channel must be an integer.")
        if self.sweep_channel not in (0, 1):
            raise ValueError("sweep_channel must be 0 (left) or 1 (right).")
        finite_values = (
            self.duration_seconds, self.start_frequency_hz, self.end_frequency_hz,
            self.sweep_level_dbfs, self.marker_duration_seconds, self.marker_start_hz,
            self.marker_end_hz, self.marker_level_dbfs, self.guard_seconds, self.tail_seconds,
        )
        if not all(math.isfinite(value) for value in finite_values):
            raise ValueError("Sweep settings must all be finite.")
        nyquist = self.sample_rate_hz / 2.0
        if not 0.25 <= self.duration_seconds <= 30.0:
            raise ValueError("Sweep duration must be in the range 0.25..30 seconds.")
        if not 0 < self.start_frequency_hz < self.end_frequency_hz < nyquist:
            raise ValueError("Sweep frequency limits must be ordered and below Nyquist.")
        if not -40.0 <= self.sweep_level_dbfs <= -1.0:
            raise ValueError("Sweep level must be in the range -40..-1 dBFS.")
        if not 0.008 <= self.marker_duration_seconds <= 0.2:
            raise ValueError("Marker duration must be in the range 8..200 ms.")
        if not 0 < self.marker_start_hz < self.marker_end_hz < nyquist:
            raise ValueError("Marker frequencies must be ordered and below Nyquist.")
        if not -40.0 <= self.marker_level_dbfs <= -1.0:
            raise ValueError("Marker level must be in the range -40..-1 dBFS.")
        if not 0.02 <= self.guard_seconds <= 10.0:
            raise ValueError("Guard must be in the range 20 ms..10 seconds.")
        if not 0.1 <= self.tail_seconds <= 30.0:
            raise ValueError("Tail must be in the range 100 ms..30 seconds.")
