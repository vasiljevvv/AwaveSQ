"""End-to-end periodic stimulus acquisition over independent USB ADC and DAC streams.

The use case deliberately reports independent clock diagnostics only. It does
not claim a common ADC/DAC time origin, latency calibration, or drift correction.
"""
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import CancelledError
from threading import Event
import hashlib
from numbers import Real

import numpy as np

from awavesq.application.use_cases.capture_level_monitor import (
    CaptureLevelMetrics,
    CaptureLevelMonitor,
)
from awavesq.application.use_cases.audio_clock_monitor import (
    AudioClockDiagnostics,
    AudioClockMonitor,
)
from awavesq.application.use_cases.audio_devices import MeasurementAudioSession
from awavesq.application.use_cases.periodic_playback import (
    PeriodicStimulusFeeder,
    PrimePeriodicPlayback,
)


@dataclass(frozen=True, slots=True)
class PeriodicAcquisitionResult:
    """Immutable capture plus callback timing and loss diagnostics."""

    measured_samples: np.ndarray
    pre_roll_samples: np.ndarray
    measured_first_frame_index: int
    microphone_device_id: str
    output_device_id: str
    microphone_channel: int
    active_output_channel: int
    output_channels: int
    periodic_stimulus_sha256: str
    periodic_stimulus_samples: int
    capture_block_count: int
    playback_timing_block_count: int
    requested_duration_seconds: float
    actual_capture_duration_seconds: float
    sample_rate_hz: int
    clock_diagnostics: AudioClockDiagnostics
    capture_overflowed: bool
    playback_underflowed: bool
    analog_gain_db: float = 0.0
    calibration_file_sha256: str | None = None
    orientation_degrees: int | None = None
    capture_level_metrics: CaptureLevelMetrics | None = None

    def __post_init__(self) -> None:
        for name in ("measured_samples", "pre_roll_samples"):
            values = np.array(getattr(self, name), dtype=np.float32, copy=True)
            if values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError(f"{name} must be a finite mono array.")
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        if self.measured_samples.size < 1 or self.pre_roll_samples.size < 1:
            raise ValueError("Acquisition must contain measured data and a pre-roll block.")
        metrics = self.capture_level_metrics
        if metrics is None:
            monitor = CaptureLevelMonitor()
            monitor.update(self.measured_samples)
            metrics = monitor.metrics()
            object.__setattr__(self, "capture_level_metrics", metrics)
        if metrics.sample_count != self.measured_samples.size:
            raise ValueError("Capture level metrics do not match the measured ADC sample count.")
        if (
            isinstance(self.measured_first_frame_index, bool)
            or not isinstance(self.measured_first_frame_index, int)
            or self.measured_first_frame_index < 0
        ):
            raise ValueError("measured_first_frame_index must be a non-negative integer.")
        if self.sample_rate_hz < 8_000 or self.capture_block_count < 1:
            raise ValueError("Acquisition metadata is invalid.")
        if not self.microphone_device_id.strip() or not self.output_device_id.strip():
            raise ValueError("Acquisition device identities must not be empty.")
        if (
            isinstance(self.output_channels, bool)
            or not isinstance(self.output_channels, int)
            or self.output_channels < 1
        ):
            raise ValueError("Acquisition output channel count is invalid.")
        if (
            isinstance(self.microphone_channel, bool)
            or not isinstance(self.microphone_channel, int)
            or self.microphone_channel < 0
            or isinstance(self.active_output_channel, bool)
            or not isinstance(self.active_output_channel, int)
            or not 0 <= self.active_output_channel < self.output_channels
        ):
            raise ValueError("Acquisition channel routing metadata is invalid.")
        if self.analog_gain_db is not None and (
            isinstance(self.analog_gain_db, (bool, np.bool_))
            or not isinstance(self.analog_gain_db, (Real, np.integer, np.floating))
            or not np.isfinite(self.analog_gain_db)
        ):
            raise ValueError("Acquisition analog gain must be finite or unknown (None).")
        if isinstance(self.orientation_degrees, bool) or self.orientation_degrees not in (None, 0, 90, 180, 270):
            raise ValueError("Acquisition microphone orientation is invalid.")
        if self.calibration_file_sha256 is not None and (
            not isinstance(self.calibration_file_sha256, str)
            or len(self.calibration_file_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.calibration_file_sha256)
        ):
            raise ValueError("Acquisition calibration SHA-256 is invalid.")
        if (
            isinstance(self.periodic_stimulus_samples, bool)
            or not isinstance(self.periodic_stimulus_samples, int)
            or self.periodic_stimulus_samples < 2
            or len(self.periodic_stimulus_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.periodic_stimulus_sha256)
        ):
            raise ValueError("Periodic stimulus identity metadata is invalid.")


class RunPeriodicAcquisition:
    """Acquire one periodic stimulus while preserving ADC/DAC timing evidence.

    Capture is started by OpenMeasurementAudioSession. One complete ADC block
    is retained as pre-roll before DAC playback starts. The playback feeder is
    replenished once per captured block, maintaining a bounded lead established
    by the initial queue priming. Any callback overflow/underflow invalidates
    the run instead of silently accepting zero-filled or missing samples.
    """

    def execute(
        self,
        session: MeasurementAudioSession,
        periodic_samples: np.ndarray,
        *,
        duration_seconds: float,
        block_size_frames: int,
        active_output_channel: int,
        preload_blocks: int = 8,
        capture_timeout_seconds: float = 2.0,
        analog_gain_db: float | None = None,
        calibration_file_sha256: str | None = None,
        orientation_degrees: int | None = None,
        cancel_event: Event | None = None,
    ) -> PeriodicAcquisitionResult:
        if not np.isfinite(duration_seconds) or duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive and finite.")
        if isinstance(block_size_frames, bool) or not isinstance(block_size_frames, int) or block_size_frames < 1:
            raise ValueError("block_size_frames must be a positive integer.")
        if not np.isfinite(capture_timeout_seconds) or capture_timeout_seconds <= 0:
            raise ValueError("capture_timeout_seconds must be positive and finite.")
        if analog_gain_db is not None and (
            isinstance(analog_gain_db, (bool, np.bool_))
            or not isinstance(analog_gain_db, (Real, np.integer, np.floating))
            or not np.isfinite(analog_gain_db)
        ):
            raise ValueError("analog_gain_db must be finite or unknown (None).")
        if isinstance(orientation_degrees, bool) or orientation_degrees not in (None, 0, 90, 180, 270):
            raise ValueError("orientation_degrees must be 0, 90, 180, 270 or None.")
        if calibration_file_sha256 is not None and (
            not isinstance(calibration_file_sha256, str)
            or len(calibration_file_sha256) != 64
            or any(character not in "0123456789abcdef" for character in calibration_file_sha256)
        ):
            raise ValueError("calibration_file_sha256 must be a lowercase SHA-256 digest.")
        periodic_signal = np.array(periodic_samples, dtype=np.float32, copy=True)
        if periodic_signal.ndim != 1 or periodic_signal.size < 2 or not np.isfinite(periodic_signal).all():
            raise ValueError("Periodic stimulus must be a finite mono array with at least two samples.")
        stimulus_digest = hashlib.sha256(periodic_signal.tobytes()).hexdigest()
        rate = session.sample_rate_hz
        target_frames = int(np.ceil(duration_seconds * rate))
        full_blocks = target_frames // block_size_frames
        if full_blocks < 1:
            raise ValueError("Requested duration must contain at least one full playback block.")
        preload_blocks = min(preload_blocks, full_blocks)

        monitor = AudioClockMonitor(rate)

        def check_cancelled(*, playback_started: bool = False) -> None:
            if cancel_event is not None and cancel_event.is_set():
                error = CancelledError("Periodic MMM acquisition cancelled.")
                if playback_started:
                    try:
                        session.playback_stream.finish()
                    except Exception as cleanup_error:
                        if hasattr(error, "add_note"):
                            error.add_note(
                                f"Playback finish during cancellation also failed: "
                                f"{type(cleanup_error).__name__}: {cleanup_error}"
                            )
                raise error

        def read_capture_block(*, playback_started: bool = False):
            try:
                return session.capture_stream.read_block(capture_timeout_seconds)
            except TimeoutError:
                check_cancelled(playback_started=playback_started)
                raise

        check_cancelled()

        # The first block is an explicit pre-roll; it is not mixed into the
        # response calculation because it precedes the DAC start request. It
        # still contributes a valid ADC clock observation.
        pre_roll = read_capture_block()
        check_cancelled()
        if pre_roll.overflowed:
            raise RuntimeError("USB microphone overflow occurred during pre-roll.")
        if np.any(np.abs(pre_roll.samples) >= 1.0):
            raise RuntimeError("ADC clipping detected during MMM pre-roll; run rejected.")
        if pre_roll.samples.size != block_size_frames:
            raise RuntimeError("USB microphone callback block size changed during pre-roll.")
        monitor.add_capture_block(pre_roll)

        feeder = PeriodicStimulusFeeder(
            periodic_signal,
            output_channels=session.output_channels,
            active_channel=active_output_channel,
        )
        check_cancelled()
        prime = PrimePeriodicPlayback().execute(
            session.playback_stream,
            feeder,
            block_size_frames=block_size_frames,
            preload_blocks=preload_blocks,
        )
        if prime.frames_queued > target_frames:
            raise RuntimeError("Playback prefill exceeds the requested acquisition duration.")

        captured: list[np.ndarray] = []
        level_monitor = CaptureLevelMonitor()
        capture_blocks = 0
        timing_blocks = 0
        expected_capture_frame = pre_roll.first_frame_index + pre_roll.samples.size
        measured_first_frame_index = expected_capture_frame
        previous_capture_time_ns = pre_roll.adc_time_ns
        expected_playback_frame = 0
        capture_overflow = False
        playback_underflow = False
        captured_frames = 0
        queued_frames = prime.frames_queued
        if queued_frames >= target_frames:
            session.playback_stream.finish()

        try:
            while captured_frames < target_frames:
                check_cancelled(playback_started=True)
                block = read_capture_block(playback_started=True)
                check_cancelled(playback_started=True)
                if block.samples.size != block_size_frames:
                    raise RuntimeError("USB microphone callback block size changed during acquisition.")
                capture_blocks += 1
                if block.overflowed:
                    capture_overflow = True
                    raise RuntimeError("USB microphone callback overflow; acquisition rejected.")
                if block.first_frame_index != expected_capture_frame:
                    raise RuntimeError("USB microphone frame-index discontinuity; acquisition rejected.")
                if block.adc_time_ns <= previous_capture_time_ns:
                    raise RuntimeError("USB microphone ADC timestamps are not increasing.")
                expected_capture_frame += block.samples.size
                previous_capture_time_ns = block.adc_time_ns
                monitor.add_capture_block(block)
                remaining = target_frames - captured_frames
                level_monitor.update(block.samples[:remaining])
                if level_monitor.metrics().clipped_sample_count:
                    session.playback_stream.finish()
                    raise RuntimeError("ADC clipping detected during MMM periodic capture; run rejected.")
                captured.append(np.array(block.samples[:remaining], copy=True))
                captured_frames += min(remaining, block.samples.size)

                # Keep the DAC queue supplied while ADC callbacks are drained.
                if queued_frames < target_frames:
                    next_count = min(block_size_frames, target_frames - queued_frames)
                    next_frames = feeder.next_block(next_count)
                    if session.playback_stream.write(next_frames):
                        raise RuntimeError("DAC playback queue overflow; acquisition rejected.")
                    queued_frames += next_count
                    if queued_frames >= target_frames:
                        session.playback_stream.finish()

                # Drain all currently available DAC timing observations without
                # blocking the capture cadence. The timeout is intentionally tiny.
                while True:
                    try:
                        timing = session.playback_stream.read_timing_block(0.001)
                    except (TimeoutError, RuntimeError):
                        break
                    if timing.underflowed:
                        playback_underflow = True
                        raise RuntimeError("DAC playback underflow; acquisition rejected.")
                    if timing.first_frame_index != expected_playback_frame:
                        raise RuntimeError("DAC frame-index discontinuity; acquisition rejected.")
                    expected_playback_frame += timing.frame_count
                    monitor.add_playback_block(timing)
                    timing_blocks += 1

            # Collect timing callbacks already queued after the last capture block.
            while True:
                try:
                    timing = session.playback_stream.read_timing_block(0.001)
                except (TimeoutError, RuntimeError):
                    break
                if timing.underflowed:
                    playback_underflow = True
                    raise RuntimeError("DAC playback underflow; acquisition rejected.")
                if timing.first_frame_index != expected_playback_frame:
                    raise RuntimeError("DAC frame-index discontinuity; acquisition rejected.")
                expected_playback_frame += timing.frame_count
                monitor.add_playback_block(timing)
                timing_blocks += 1
        finally:
            # The owning MeasurementAudioSession remains responsible for close;
            # this use case does not unexpectedly tear down caller-owned streams.
            pass

        if expected_playback_frame < target_frames:
            raise RuntimeError(
                "DAC callback timing does not cover the complete stimulus; acquisition rejected."
            )

        capture_diagnostics = getattr(session.capture_stream, "diagnostics", None)
        playback_diagnostics = getattr(session.playback_stream, "diagnostics", None)
        if capture_diagnostics is not None and (
            getattr(capture_diagnostics, "dropped_blocks", 0)
            or getattr(capture_diagnostics, "dropped_frames", 0)
            or getattr(capture_diagnostics, "malformed_blocks", 0)
        ):
            raise RuntimeError("USB capture callback loss detected; acquisition rejected.")
        if playback_diagnostics is not None and (
            getattr(playback_diagnostics, "dropped_input_blocks", 0)
            or getattr(playback_diagnostics, "dropped_input_frames", 0)
            or getattr(playback_diagnostics, "underrun_blocks", 0)
            or getattr(playback_diagnostics, "underrun_frames", 0)
            or getattr(playback_diagnostics, "dropped_timing_blocks", 0)
        ):
            raise RuntimeError("DAC callback loss detected; acquisition rejected.")

        measured = np.concatenate(captured).astype(np.float32, copy=False)
        measured = measured[:target_frames]
        return PeriodicAcquisitionResult(
            measured_samples=measured,
            pre_roll_samples=pre_roll.samples,
            measured_first_frame_index=measured_first_frame_index,
            microphone_device_id=session.microphone.device_id,
            output_device_id=session.output.device_id,
            microphone_channel=session.microphone_channel,
            active_output_channel=active_output_channel,
            output_channels=session.output_channels,
            periodic_stimulus_sha256=stimulus_digest,
            periodic_stimulus_samples=periodic_signal.size,
            capture_block_count=capture_blocks,
            playback_timing_block_count=timing_blocks,
            requested_duration_seconds=duration_seconds,
            actual_capture_duration_seconds=measured.size / rate,
            sample_rate_hz=rate,
            clock_diagnostics=monitor.diagnostics(),
            capture_overflowed=capture_overflow,
            playback_underflowed=playback_underflow,
            analog_gain_db=(None if analog_gain_db is None else float(analog_gain_db)),
            calibration_file_sha256=calibration_file_sha256,
            orientation_degrees=orientation_degrees,
            capture_level_metrics=level_monitor.metrics(),
        )
