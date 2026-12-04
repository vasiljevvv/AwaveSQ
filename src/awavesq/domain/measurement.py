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
class MmmAveragingPreset:
    """Reference MMM frame-count guidance; frames are not independent samples."""

    minimum_segments: int
    recommended_segments: int
    maximum_segments: int

    def __post_init__(self) -> None:
        if not (1 <= self.minimum_segments <= self.recommended_segments <= self.maximum_segments):
            raise ValueError("MMM averaging preset segment limits are inconsistent.")


_WIDEBAND_MMM_PRESET = MmmAveragingPreset(90, 100, 100)
_MIDRANGE_MMM_PRESET = MmmAveragingPreset(70, 80, 80)
_SUBWOOFER_MMM_PRESET = MmmAveragingPreset(40, 50, 50)

_MMM_AVERAGING_PRESETS = {
    "wideband": _WIDEBAND_MMM_PRESET,
    "fullrange": _WIDEBAND_MMM_PRESET,
    "coaxial": _WIDEBAND_MMM_PRESET,
    "tweeter": _WIDEBAND_MMM_PRESET,
    "midrange": _MIDRANGE_MMM_PRESET,
    "midbass": _MIDRANGE_MMM_PRESET,
    "subwoofer": _SUBWOOFER_MMM_PRESET,
    "sub": _SUBWOOFER_MMM_PRESET,
}


def mmm_averaging_preset(speaker_class: str) -> MmmAveragingPreset:
    """Return recommended processed-frame counts for a driver class."""
    try:
        return _MMM_AVERAGING_PRESETS[speaker_class.strip().lower()]
    except (AttributeError, KeyError) as exc:
        raise ValueError(
            "speaker_class must be wideband, fullrange, tweeter, midrange, "
            "midbass, coaxial, subwoofer or sub."
        ) from exc


def mmm_capture_duration_seconds(sample_rate_hz: int, segment_length_samples: int, hop_length_samples: int, segment_count: int) -> float:
    """Exact capture duration needed to obtain N complete overlapping frames."""
    values = (sample_rate_hz, segment_length_samples, hop_length_samples, segment_count)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise TypeError("MMM timing parameters must be integers.")
    if sample_rate_hz <= 0 or segment_length_samples <= 0 or hop_length_samples <= 0:
        raise ValueError("MMM sample rate, segment and hop lengths must be positive.")
    if hop_length_samples > segment_length_samples or segment_count < 1:
        raise ValueError("MMM hop must not exceed segment length and count must be positive.")
    required_samples = segment_length_samples + (segment_count - 1) * hop_length_samples
    return required_samples / sample_rate_hz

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
        minimum_duration = mmm_capture_duration_seconds(
            self.acquisition.sample_rate_hz,
            self.segment_length_samples,
            self.hop_length_samples,
            2,
        )
        if self.duration_seconds < minimum_duration:
            raise ValueError(
                f"duration_seconds must be at least {minimum_duration:.6f} seconds "
                "to contain two complete overlapping MMM frames."
            )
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
