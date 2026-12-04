"""Clock-domain estimation primitives for independent USB ADC and DAC streams.

No audio I/O lives here. Infrastructure adapters feed hardware timestamps and
monotonic frame counters; the estimator reports measured rate and fit quality.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ClockDriftEstimate:
    nominal_sample_rate_hz: int
    measured_sample_rate_hz: float
    drift_ppm: float
    residual_rms_ms: float
    observation_count: int
    observation_span_seconds: float
    valid: bool


class AudioClockDriftEstimator:
    """Fit frame position against a stream hardware timebase.

    Instantiate one estimator per stream (USB microphone ADC and playback DAC).
    Never merge their counters. Use the same PortAudio timebase for timestamps
    where the backend guarantees it, then compare the independently estimated
    rates. This estimator does not itself resample or correct captured audio.
    """

    def __init__(
        self, nominal_sample_rate_hz: int, *, minimum_observations: int = 8,
        minimum_span_seconds: float = 2.0, maximum_residual_rms_ms: float = 1.0,
    ) -> None:
        if isinstance(nominal_sample_rate_hz, bool) or not isinstance(nominal_sample_rate_hz, int) or nominal_sample_rate_hz < 8_000:
            raise ValueError("Nominal sample rate must be an integer of at least 8000 Hz.")
        if isinstance(minimum_observations, bool) or not isinstance(minimum_observations, int) or minimum_observations < 3:
            raise ValueError("At least three clock observations are required.")
        if not np.isfinite(minimum_span_seconds) or minimum_span_seconds <= 0:
            raise ValueError("Minimum clock observation span must be positive.")
        if not np.isfinite(maximum_residual_rms_ms) or maximum_residual_rms_ms <= 0:
            raise ValueError("Maximum residual RMS must be positive.")
        self.nominal_sample_rate_hz = nominal_sample_rate_hz
        self.minimum_observations = minimum_observations
        self.minimum_span_seconds = float(minimum_span_seconds)
        self.maximum_residual_rms_ms = float(maximum_residual_rms_ms)
        self._observations: list[tuple[int, int]] = []

    def add_observation(self, first_frame_index: int, stream_time_ns: int) -> None:
        """Add the first-sample frame index and its hardware stream timestamp."""
        for name, value in (("first_frame_index", first_frame_index), ("stream_time_ns", stream_time_ns)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self._observations:
            previous_frame, previous_time = self._observations[-1]
            if first_frame_index <= previous_frame or stream_time_ns <= previous_time:
                raise ValueError("Audio clock observations must be strictly increasing.")
        self._observations.append((first_frame_index, stream_time_ns))
        if len(self._observations) > 512:
            self._observations = self._observations[-512:]

    def estimate(self) -> ClockDriftEstimate:
        """Return a linear clock-rate estimate and an explicit validity flag."""
        count = len(self._observations)
        if count < 2:
            return ClockDriftEstimate(self.nominal_sample_rate_hz, float("nan"), float("nan"), float("inf"), count, 0.0, False)
        frames = np.asarray([item[0] for item in self._observations], dtype=np.float64)
        times_ns = np.asarray([item[1] for item in self._observations], dtype=np.float64)
        times = (times_ns - times_ns[0]) * 1e-9
        span = float(times[-1])
        if span <= 0.0:
            raise ValueError("Audio clock timestamp span must be positive.")
        centered_times = times - float(np.mean(times))
        centered_frames = frames - float(np.mean(frames))
        denominator = float(np.dot(centered_times, centered_times))
        if denominator <= 0.0:
            raise ValueError("Audio clock timestamps do not span measurable time.")
        measured_rate = float(np.dot(centered_times, centered_frames) / denominator)
        intercept = float(np.mean(frames) - measured_rate * np.mean(times))
        residual_samples = frames - (intercept + measured_rate * times)
        residual_rms_ms = float(np.sqrt(np.mean(residual_samples ** 2)) / measured_rate * 1000.0)
        drift_ppm = (measured_rate / self.nominal_sample_rate_hz - 1.0) * 1e6
        valid = (
            count >= self.minimum_observations
            and span >= self.minimum_span_seconds
            and np.isfinite(measured_rate)
            and measured_rate > 0.0
            and residual_rms_ms <= self.maximum_residual_rms_ms
        )
        return ClockDriftEstimate(
            self.nominal_sample_rate_hz, measured_rate, drift_ppm, residual_rms_ms,
            count, span, valid,
        )

@dataclass(frozen=True, slots=True)
class ClockDomainComparison:
    capture_rate_hz: float
    playback_rate_hz: float
    relative_drift_ppm: float
    combined_residual_rms_ms: float


def compare_clock_domains(
    capture: ClockDriftEstimate, playback: ClockDriftEstimate
) -> ClockDomainComparison:
    """Compare independently estimated ADC and DAC clocks; reject weak fits."""
    if not capture.valid or not playback.valid:
        raise ValueError("Both ADC and DAC clock estimates must be valid before comparison.")
    if capture.nominal_sample_rate_hz != playback.nominal_sample_rate_hz:
        raise ValueError("ADC and DAC nominal sample rates must match for drift comparison.")
    if capture.measured_sample_rate_hz <= 0.0 or playback.measured_sample_rate_hz <= 0.0:
        raise ValueError("Measured ADC and DAC sample rates must be positive.")
    relative_ppm = (capture.measured_sample_rate_hz / playback.measured_sample_rate_hz - 1.0) * 1e6
    combined_residual = float(np.hypot(capture.residual_rms_ms, playback.residual_rms_ms))
    return ClockDomainComparison(
        capture.measured_sample_rate_hz, playback.measured_sample_rate_hz,
        relative_ppm, combined_residual,
    )
