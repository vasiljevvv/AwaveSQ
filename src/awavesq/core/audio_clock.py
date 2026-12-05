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


@dataclass(frozen=True, slots=True)
class ClockTimelineEstimate:
    """Map one stream's sample-frame counter onto host monotonic time."""

    nominal_sample_rate_hz: int
    measured_sample_rate_hz: float
    frame_zero_monotonic_ns: float
    residual_rms_ms: float
    frame_zero_uncertainty_ms: float
    observation_count: int
    observation_span_seconds: float
    valid: bool
    rate_uncertainty_ppm: float = float("inf")


class AudioSampleTimelineEstimator:
    """Fit sample timestamps already translated into the host monotonic domain.

    The caller must translate each PortAudio sample timestamp to host monotonic
    time using the same callback's currentTime and callback-entry monotonic
    timestamp. This estimator never assumes ADC and DAC stream clocks share an
    epoch.
    """

    def __init__(
        self,
        nominal_sample_rate_hz: int,
        *,
        minimum_observations: int = 8,
        minimum_span_seconds: float = 2.0,
        maximum_residual_rms_ms: float = 0.25,
    ) -> None:
        if (
            isinstance(nominal_sample_rate_hz, bool)
            or not isinstance(nominal_sample_rate_hz, int)
            or nominal_sample_rate_hz < 8_000
        ):
            raise ValueError("Nominal sample rate must be an integer of at least 8000 Hz.")
        if isinstance(minimum_observations, bool) or not isinstance(minimum_observations, int) or minimum_observations < 3:
            raise ValueError("At least three timeline observations are required.")
        if not np.isfinite(minimum_span_seconds) or minimum_span_seconds <= 0:
            raise ValueError("Minimum timeline span must be positive.")
        if not np.isfinite(maximum_residual_rms_ms) or maximum_residual_rms_ms <= 0:
            raise ValueError("Maximum timeline residual must be positive.")
        self.nominal_sample_rate_hz = nominal_sample_rate_hz
        self.minimum_observations = minimum_observations
        self.minimum_span_seconds = float(minimum_span_seconds)
        self.maximum_residual_rms_ms = float(maximum_residual_rms_ms)
        self._observations: list[tuple[int, int]] = []

    def add_observation(self, frame_index: int, sample_monotonic_ns: int) -> None:
        if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
            raise ValueError("frame_index must be a non-negative integer.")
        if isinstance(sample_monotonic_ns, bool) or not isinstance(sample_monotonic_ns, int) or sample_monotonic_ns <= 0:
            raise ValueError("sample_monotonic_ns must be a positive integer.")
        if self._observations:
            previous_frame, previous_time = self._observations[-1]
            if frame_index <= previous_frame or sample_monotonic_ns <= previous_time:
                raise ValueError("Sample timeline observations must be strictly increasing.")
        self._observations.append((frame_index, sample_monotonic_ns))
        if len(self._observations) > 512:
            self._observations = self._observations[-512:]

    def estimate(self) -> ClockTimelineEstimate:
        count = len(self._observations)
        if count < 2:
            return ClockTimelineEstimate(
                self.nominal_sample_rate_hz, float("nan"), float("nan"),
                float("inf"), float("inf"), count, 0.0, False,
            )
        frames = np.asarray([item[0] for item in self._observations], dtype=np.float64)
        times_ns = np.asarray([item[1] for item in self._observations], dtype=np.float64)
        centered_frames = frames - float(np.mean(frames))
        centered_times = times_ns - float(np.mean(times_ns))
        denominator = float(np.dot(centered_frames, centered_frames))
        if denominator <= 0.0:
            raise ValueError("Sample timeline frame positions do not span measurable time.")
        ns_per_frame = float(np.dot(centered_frames, centered_times) / denominator)
        if not np.isfinite(ns_per_frame) or ns_per_frame <= 0.0:
            raise ValueError("Sample timeline rate is invalid.")
        intercept_ns = float(np.mean(times_ns) - ns_per_frame * np.mean(frames))
        residual_ns = times_ns - (intercept_ns + ns_per_frame * frames)
        residual_rms_ns = float(np.sqrt(np.mean(residual_ns ** 2)))
        residual_rms_ms = residual_rms_ns / 1e6
        measured_rate = 1e9 / ns_per_frame
        span = float((times_ns[-1] - times_ns[0]) * 1e-9)
        origin_uncertainty_ms = (
            residual_rms_ns
            * np.sqrt(1.0 / count + float(np.mean(frames)) ** 2 / denominator)
            / 1e6
        )
        slope_uncertainty_ns_per_frame = residual_rms_ns / np.sqrt(denominator)
        rate_uncertainty_ppm = (
            slope_uncertainty_ns_per_frame / ns_per_frame * 1e6
        )
        valid = (
            count >= self.minimum_observations
            and span >= self.minimum_span_seconds
            and np.isfinite(measured_rate)
            and measured_rate > 0.0
            and residual_rms_ms <= self.maximum_residual_rms_ms
        )
        return ClockTimelineEstimate(
            self.nominal_sample_rate_hz,
            measured_rate,
            intercept_ns,
            residual_rms_ms,
            float(origin_uncertainty_ms),
            count,
            span,
            valid,
            float(rate_uncertainty_ppm),
        )


@dataclass(frozen=True, slots=True)
class AudioClockAlignment:
    """Estimated relative ADC/DAC sample timeline with an explicit confidence gate."""

    capture: ClockTimelineEstimate
    playback: ClockTimelineEstimate
    playback_frame_at_capture_frame_zero: float
    origin_uncertainty_samples: float
    valid: bool
    relative_rate_uncertainty_ppm: float = float("inf")


def align_audio_clock_timelines(
    capture: ClockTimelineEstimate,
    playback: ClockTimelineEstimate,
    *,
    maximum_origin_uncertainty_samples: float = 2.0,
) -> AudioClockAlignment:
    """Estimate DAC frame position at ADC frame zero using host-monotonic epochs."""
    if not np.isfinite(maximum_origin_uncertainty_samples) or maximum_origin_uncertainty_samples <= 0:
        raise ValueError("Maximum origin uncertainty must be positive.")
    if capture.nominal_sample_rate_hz != playback.nominal_sample_rate_hz:
        raise ValueError("ADC and DAC nominal sample rates must match.")
    if not capture.valid or not playback.valid:
        return AudioClockAlignment(capture, playback, float("nan"), float("inf"), False)
    offset_seconds = (capture.frame_zero_monotonic_ns - playback.frame_zero_monotonic_ns) * 1e-9
    playback_frame = offset_seconds * playback.measured_sample_rate_hz
    uncertainty_ms = float(np.hypot(
        capture.frame_zero_uncertainty_ms,
        playback.frame_zero_uncertainty_ms,
    ))
    uncertainty_samples = uncertainty_ms * playback.measured_sample_rate_hz / 1000.0
    valid = (
        np.isfinite(playback_frame)
        and np.isfinite(uncertainty_samples)
        and uncertainty_samples <= maximum_origin_uncertainty_samples
    )
    relative_rate_uncertainty_ppm = float(np.hypot(
        capture.rate_uncertainty_ppm,
        playback.rate_uncertainty_ppm,
    ))
    valid = valid and np.isfinite(relative_rate_uncertainty_ppm)
    return AudioClockAlignment(
        capture,
        playback,
        float(playback_frame),
        float(uncertainty_samples),
        bool(valid),
        relative_rate_uncertainty_ppm,
    )


def estimate_alignment_uncertainty_samples(
    capture_first_frame_index: int,
    capture_frame_count: int,
    alignment: AudioClockAlignment,
) -> float:
    """Bound relative reference-position uncertainty through the capture interval."""
    if not alignment.valid:
        return float("inf")
    if (
        isinstance(capture_first_frame_index, bool)
        or not isinstance(capture_first_frame_index, int)
        or capture_first_frame_index < 0
    ):
        raise ValueError("capture_first_frame_index must be a non-negative integer.")
    if (
        isinstance(capture_frame_count, bool)
        or not isinstance(capture_frame_count, int)
        or capture_frame_count < 1
    ):
        raise ValueError("capture_frame_count must be a positive integer.")
    frame_span = capture_first_frame_index + capture_frame_count
    rate_uncertainty_samples = (
        frame_span * alignment.relative_rate_uncertainty_ppm / 1e6
    )
    return float(np.hypot(
        alignment.origin_uncertainty_samples,
        rate_uncertainty_samples,
    ))


def build_periodic_reference_on_capture_timeline(
    periodic_samples: np.ndarray,
    *,
    capture_first_frame_index: int,
    capture_frame_count: int,
    alignment: AudioClockAlignment,
    maximum_uncertainty_samples: float = 2.0,
) -> np.ndarray:
    """Resample the known DAC period onto the measured ADC sample timeline.

    The relative clock-rate ratio compensates linear ADC/DAC sample-rate drift.
    The frame-zero offset comes from the callback-derived host-monotonic
    alignment. Linear interpolation is periodic at the loop boundary.
    """
    period = np.asarray(periodic_samples, dtype=np.float64)
    if period.ndim != 1 or period.size < 2 or not np.all(np.isfinite(period)):
        raise ValueError("Periodic reference must be a finite mono array with at least two samples.")
    if (
        isinstance(capture_first_frame_index, bool)
        or not isinstance(capture_first_frame_index, int)
        or capture_first_frame_index < 0
    ):
        raise ValueError("capture_first_frame_index must be a non-negative integer.")
    if (
        isinstance(capture_frame_count, bool)
        or not isinstance(capture_frame_count, int)
        or capture_frame_count < 1
    ):
        raise ValueError("capture_frame_count must be a positive integer.")
    if not alignment.valid:
        raise ValueError("A valid ADC/DAC timeline alignment is required for periodic reference reconstruction.")
    if (
        not np.isfinite(maximum_uncertainty_samples)
        or maximum_uncertainty_samples <= 0.0
    ):
        raise ValueError("maximum_uncertainty_samples must be positive and finite.")
    uncertainty = estimate_alignment_uncertainty_samples(
        capture_first_frame_index, capture_frame_count, alignment
    )
    if uncertainty > maximum_uncertainty_samples:
        raise ValueError(
            f"ADC/DAC reference alignment uncertainty is {uncertainty:.3f} samples; "
            f"limit is {maximum_uncertainty_samples:.3f}."
        )
    if alignment.capture.nominal_sample_rate_hz != alignment.playback.nominal_sample_rate_hz:
        raise ValueError("ADC/DAC nominal sample rates must match.")
    capture_rate = alignment.capture.measured_sample_rate_hz
    playback_rate = alignment.playback.measured_sample_rate_hz
    if (
        not np.isfinite(capture_rate)
        or not np.isfinite(playback_rate)
        or capture_rate <= 0.0
        or playback_rate <= 0.0
    ):
        raise ValueError("ADC/DAC measured sample rates must be positive and finite.")
    ratio = playback_rate / capture_rate
    positions = (
        alignment.playback_frame_at_capture_frame_zero
        + capture_first_frame_index * ratio
        + np.arange(capture_frame_count, dtype=np.float64) * ratio
    ) % period.size

    # Windowed-sinc interpolation avoids the severe high-frequency droop of
    # linear interpolation at fractional sample offsets. When mapping a faster
    # DAC clock onto a slower ADC clock, lower the reconstruction cutoff to
    # the ADC Nyquist limit to avoid aliasing.
    tap_offsets = np.arange(-31, 33, dtype=np.int64)
    half_width = 32.0
    kaiser_beta = 8.6
    kaiser_denominator = float(np.i0(kaiser_beta))
    cutoff = min(1.0, 1.0 / ratio)
    aligned = np.empty(capture_frame_count, dtype=np.float64)
    chunk_size = 32_768
    for start in range(0, capture_frame_count, chunk_size):
        stop = min(start + chunk_size, capture_frame_count)
        chunk_positions = positions[start:stop]
        base = np.floor(chunk_positions).astype(np.int64)
        fractional = chunk_positions - base
        distances = fractional[:, None] - tap_offsets[None, :]
        scaled_distance = distances / half_width
        inside = np.abs(scaled_distance) < 1.0
        window = np.zeros_like(distances)
        window[inside] = (
            np.i0(
                kaiser_beta
                * np.sqrt(1.0 - scaled_distance[inside] ** 2)
            )
            / kaiser_denominator
        )
        weights = cutoff * np.sinc(distances * cutoff) * window
        weight_sum = np.sum(weights, axis=1, keepdims=True)
        if np.any(np.abs(weight_sum) < 1e-12):
            raise ValueError("Periodic reference interpolation kernel is singular.")
        weights /= weight_sum
        indices = (base[:, None] + tap_offsets[None, :]) % period.size
        aligned[start:stop] = np.sum(period[indices] * weights, axis=1)
    result = np.asarray(aligned, dtype=np.float32)
    result.setflags(write=False)
    return result
