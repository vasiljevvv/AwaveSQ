"""Finite dual-channel Sweep acquisition with pre-roll and acoustic post-roll.

The sweep contains its own two acoustic timing markers. ADC/DAC callback
timestamps are retained as diagnostics, while marker-based clock correction
remains the authority for acoustic timing in the analysis stage.
"""
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import CancelledError
from threading import Event
import hashlib

import numpy as np

from awavesq.application.ports.audio import AudioCaptureBlock, AudioPlaybackTimingBlock
from awavesq.application.use_cases.capture_level_monitor import (
    CaptureLevelMetrics,
    CaptureLevelMonitor,
)
from awavesq.application.use_cases.audio_clock_monitor import AudioClockDiagnostics, AudioClockMonitor
from awavesq.application.use_cases.audio_devices import MeasurementAudioSession
from awavesq.core.sweep import SweepAnalysis, SweepStimulus
from awavesq.core.calibration import CalibrationCurve
from awavesq.application.use_cases.sweep import AnalyzeSweep


@dataclass(frozen=True, slots=True)
class SweepAcquisitionResult:
    """Immutable mono microphone recording and its complete acquisition evidence."""

    recording_samples: np.ndarray
    pre_roll_samples: np.ndarray
    microphone_device_id: str
    output_device_id: str
    microphone_channel: int
    output_channel_map: tuple[int, int]
    stimulus_sha256: str
    stimulus_frames: int
    post_roll_frames: int
    sample_rate_hz: int
    capture_block_count: int
    playback_timing_block_count: int
    measured_first_frame_index: int
    clock_diagnostics: AudioClockDiagnostics
    capture_overflowed: bool
    playback_underflowed: bool
    capture_level_metrics: CaptureLevelMetrics | None = None

    def __post_init__(self) -> None:
        for name in ("recording_samples", "pre_roll_samples"):
            values = np.array(getattr(self, name), dtype=np.float32, copy=True)
            if values.ndim != 1 or values.size < 1 or not np.isfinite(values).all():
                raise ValueError(f"{name} must be a finite mono array.")
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        if (
            isinstance(self.sample_rate_hz, bool)
            or not isinstance(self.sample_rate_hz, int)
            or self.sample_rate_hz < 8_000
            or isinstance(self.stimulus_frames, bool)
            or not isinstance(self.stimulus_frames, int)
            or self.stimulus_frames < 1
            or isinstance(self.post_roll_frames, bool)
            or not isinstance(self.post_roll_frames, int)
            or self.post_roll_frames < 1
        ):
            raise ValueError("Sweep acquisition sample-rate or frame metadata is invalid.")
        if self.recording_samples.size != self.stimulus_frames + self.post_roll_frames:
            raise ValueError("Sweep recording must contain exactly the requested stimulus and post-roll.")
        metrics = self.capture_level_metrics
        if metrics is None:
            monitor = CaptureLevelMonitor()
            monitor.update(self.recording_samples)
            metrics = monitor.metrics()
            object.__setattr__(self, "capture_level_metrics", metrics)
        if metrics.sample_count != self.recording_samples.size:
            raise ValueError("Sweep capture level metrics do not match the recorded ADC sample count.")
        if (
            isinstance(self.capture_block_count, bool)
            or not isinstance(self.capture_block_count, int)
            or self.capture_block_count < 1
            or isinstance(self.playback_timing_block_count, bool)
            or not isinstance(self.playback_timing_block_count, int)
            or self.playback_timing_block_count < 1
            or isinstance(self.measured_first_frame_index, bool)
            or not isinstance(self.measured_first_frame_index, int)
            or self.measured_first_frame_index < 0
        ):
            raise ValueError("Sweep acquisition callback counts or ADC frame origin are invalid.")
        if (
            not isinstance(self.microphone_device_id, str)
            or not self.microphone_device_id.strip()
            or not isinstance(self.output_device_id, str)
            or not self.output_device_id.strip()
        ):
            raise ValueError("Sweep acquisition device identities must be non-empty.")
        if (
            isinstance(self.microphone_channel, bool)
            or not isinstance(self.microphone_channel, int)
            or self.microphone_channel < 0
        ):
            raise ValueError("Sweep microphone channel is invalid.")
        if len(self.stimulus_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.stimulus_sha256
        ):
            raise ValueError("Sweep stimulus digest is invalid.")
        if self.output_channel_map != (0, 1):
            raise ValueError("Sweep stereo output must be routed to output channels 0 and 1.")
        if not isinstance(self.capture_overflowed, bool) or not isinstance(self.playback_underflowed, bool):
            raise TypeError("Sweep overflow and underflow state must be boolean.")


class RunSweepAcquisition:
    """Play one finite stereo sweep and record its full acoustic tail.

    The first ADC block is kept as pre-roll and excluded from the recording
    passed to analysis. The stimulus already contains its designed pre-marker,
    inter-marker and post-marker guards/tail. An additional post-roll is
    captured after the complete finite stimulus has been queued.
    """

    def execute(
        self,
        session: MeasurementAudioSession,
        stimulus: SweepStimulus,
        *,
        block_size_frames: int,
        active_output_channels: tuple[int, int] = (0, 1),
        post_roll_seconds: float = 0.5,
        preload_blocks: int = 8,
        capture_timeout_seconds: float = 2.0,
        cancel_event: Event | None = None,
    ) -> SweepAcquisitionResult:
        if stimulus.sample_rate != session.sample_rate_hz:
            raise ValueError("Sweep stimulus sample rate does not match the USB audio session.")
        if session.output_channels < 2:
            raise ValueError("Sweep requires a stereo playback endpoint for the acoustic timing marker.")
        if active_output_channels != (0, 1):
            raise ValueError("Sweep routing currently requires output channels (0, 1).")
        if isinstance(block_size_frames, bool) or not isinstance(block_size_frames, int) or block_size_frames < 1:
            raise ValueError("block_size_frames must be a positive integer.")
        if isinstance(preload_blocks, bool) or not isinstance(preload_blocks, int) or preload_blocks < 1:
            raise ValueError("preload_blocks must be a positive integer.")
        if not np.isfinite(post_roll_seconds) or post_roll_seconds < 0.1:
            raise ValueError("post_roll_seconds must be finite and at least 0.1 seconds.")
        if not np.isfinite(capture_timeout_seconds) or capture_timeout_seconds <= 0:
            raise ValueError("capture_timeout_seconds must be positive and finite.")

        audio = np.asarray(stimulus.audio, dtype=np.float32)
        if audio.ndim != 2 or audio.shape[1] != 2 or audio.shape[0] < 1 or not np.isfinite(audio).all():
            raise ValueError("Sweep stimulus must be a finite stereo frame array.")
        if stimulus.sweep_channel not in (0, 1):
            raise ValueError("Sweep stimulus channel must be 0 or 1.")
        stimulus_copy = np.array(audio, copy=True)
        digest = hashlib.sha256(stimulus_copy.tobytes()).hexdigest()
        rate = session.sample_rate_hz
        stimulus_frames = stimulus_copy.shape[0]
        post_roll_frames = int(np.ceil(post_roll_seconds * rate))
        capture_target = stimulus_frames + post_roll_frames
        monitor = AudioClockMonitor(rate)

        def check_cancelled(*, playback_started: bool = False) -> None:
            if cancel_event is not None and cancel_event.is_set():
                error = CancelledError("Sweep acquisition cancelled.")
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
        pre_roll = read_capture_block()
        check_cancelled()
        if pre_roll.overflowed or pre_roll.samples.size != block_size_frames:
            raise RuntimeError("USB microphone pre-roll is incomplete or overflowed.")
        if np.any(np.abs(pre_roll.samples) >= 1.0):
            raise RuntimeError("ADC clipping detected during Sweep pre-roll; run rejected.")
        monitor.add_capture_block(pre_roll)

        cursor = 0
        queued_frames = 0

        def queue_next_block() -> bool:
            nonlocal cursor, queued_frames
            if cursor >= stimulus_frames:
                return False
            stop = min(cursor + block_size_frames, stimulus_frames)
            block = np.zeros((stop - cursor, session.output_channels), dtype=np.float32)
            block[:, 0:2] = stimulus_copy[cursor:stop, :]
            if session.playback_stream.write(block):
                raise RuntimeError("Sweep DAC queue overflow; acquisition rejected.")
            queued_frames += stop - cursor
            cursor = stop
            return True

        for _ in range(min(preload_blocks, int(np.ceil(stimulus_frames / block_size_frames)))):
            queue_next_block()
        check_cancelled()
        session.playback_stream.start()
        if cursor >= stimulus_frames:
            session.playback_stream.finish()

        captured: list[np.ndarray] = []
        level_monitor = CaptureLevelMonitor()
        capture_blocks = 0
        timing_blocks = 0
        expected_capture_frame = pre_roll.first_frame_index + pre_roll.samples.size
        measured_first_frame_index = expected_capture_frame
        previous_adc_time = pre_roll.adc_time_ns
        expected_dac_frame = 0
        captured_frames = 0
        while captured_frames < capture_target:
            check_cancelled(playback_started=True)
            block: AudioCaptureBlock = read_capture_block(playback_started=True)
            check_cancelled(playback_started=True)
            if block.samples.size != block_size_frames:
                raise RuntimeError("USB microphone callback block size changed during Sweep.")
            if block.overflowed:
                raise RuntimeError("USB microphone ADC overflow during Sweep; acquisition rejected.")
            if block.first_frame_index != expected_capture_frame:
                raise RuntimeError("USB microphone frame-index discontinuity during Sweep.")
            if block.adc_time_ns <= previous_adc_time:
                raise RuntimeError("USB microphone ADC timestamps are not increasing.")
            expected_capture_frame += block.samples.size
            previous_adc_time = block.adc_time_ns
            capture_blocks += 1
            monitor.add_capture_block(block)
            count = min(block.samples.size, capture_target - captured_frames)
            level_monitor.update(block.samples[:count])
            if level_monitor.metrics().clipped_sample_count:
                session.playback_stream.finish()
                raise RuntimeError("ADC clipping detected during Sweep capture; run rejected.")
            captured.append(np.array(block.samples[:count], copy=True))
            captured_frames += count

            if cursor < stimulus_frames:
                queue_next_block()
                if cursor >= stimulus_frames:
                    session.playback_stream.finish()

            while True:
                try:
                    timing: AudioPlaybackTimingBlock = session.playback_stream.read_timing_block(0.001)
                except (TimeoutError, RuntimeError):
                    break
                if timing.underflowed:
                    raise RuntimeError("Sweep DAC underflow; acquisition rejected.")
                if timing.first_frame_index != expected_dac_frame:
                    raise RuntimeError("Sweep DAC frame-index discontinuity.")
                expected_dac_frame += timing.frame_count
                monitor.add_playback_block(timing)
                timing_blocks += 1

        while True:
            try:
                timing = session.playback_stream.read_timing_block(0.001)
            except (TimeoutError, RuntimeError):
                break
            if timing.underflowed:
                raise RuntimeError("Sweep DAC underflow; acquisition rejected.")
            if timing.first_frame_index != expected_dac_frame:
                raise RuntimeError("Sweep DAC frame-index discontinuity.")
            expected_dac_frame += timing.frame_count
            monitor.add_playback_block(timing)
            timing_blocks += 1

        if queued_frames != stimulus_frames or expected_dac_frame < stimulus_frames:
            raise RuntimeError("DAC timing does not cover the complete Sweep stimulus.")
        capture_diagnostics = getattr(session.capture_stream, "diagnostics", None)
        playback_diagnostics = getattr(session.playback_stream, "diagnostics", None)
        if capture_diagnostics is not None and any(
            getattr(capture_diagnostics, name, 0)
            for name in ("dropped_blocks", "dropped_frames", "malformed_blocks")
        ):
            raise RuntimeError("USB capture callback loss detected during Sweep.")
        if playback_diagnostics is not None and any(
            getattr(playback_diagnostics, name, 0)
            for name in (
                "dropped_input_blocks", "dropped_input_frames", "underrun_blocks",
                "underrun_frames", "dropped_timing_blocks",
            )
        ):
            raise RuntimeError("DAC callback loss detected during Sweep.")

        recording = np.concatenate(captured).astype(np.float32, copy=False)[:capture_target]
        return SweepAcquisitionResult(
            recording_samples=recording,
            pre_roll_samples=pre_roll.samples,
            microphone_device_id=session.microphone.device_id,
            output_device_id=session.output.device_id,
            microphone_channel=session.microphone_channel,
            output_channel_map=(0, 1),
            stimulus_sha256=digest,
            stimulus_frames=stimulus_frames,
            post_roll_frames=post_roll_frames,
            sample_rate_hz=rate,
            capture_block_count=capture_blocks,
            playback_timing_block_count=timing_blocks,
            measured_first_frame_index=measured_first_frame_index,
            clock_diagnostics=monitor.diagnostics(),
            capture_overflowed=False,
            playback_underflowed=False,
            capture_level_metrics=level_monitor.metrics(),
        )



class AnalyzeAcquiredSweep:
    """Verify provenance and analyze a recording acquired through the USB session."""

    def execute(
        self,
        acquisition: SweepAcquisitionResult,
        stimulus: SweepStimulus,
        *,
        timing_reference_id: str,
        timing_session_id: str,
        calibration: CalibrationCurve | None = None,
    ) -> SweepAnalysis:
        if acquisition.capture_overflowed or acquisition.playback_underflowed:
            raise ValueError("Sweep acquisition contains an ADC overflow or DAC underflow.")
        if acquisition.capture_level_metrics is None or not acquisition.capture_level_metrics.passed:
            raise ValueError("Sweep ADC capture is clipped and cannot be analyzed.")
        if acquisition.sample_rate_hz != stimulus.sample_rate:
            raise ValueError("Sweep stimulus sample rate does not match the acquired recording.")
        if acquisition.stimulus_frames != stimulus.audio.shape[0]:
            raise ValueError("Sweep stimulus duration does not match the acquired recording.")
        expected_digest = hashlib.sha256(
            np.asarray(stimulus.audio, dtype=np.float32).tobytes()
        ).hexdigest()
        if acquisition.stimulus_sha256 != expected_digest:
            raise ValueError("Sweep stimulus does not match the exact stereo signal played during acquisition.")
        if acquisition.recording_samples.size < acquisition.stimulus_frames + acquisition.post_roll_frames:
            raise ValueError("Sweep recording is missing its requested acoustic post-roll.")
        if (
            not isinstance(timing_reference_id, str)
            or not timing_reference_id.strip()
            or not isinstance(timing_session_id, str)
            or not timing_session_id.strip()
        ):
            raise ValueError("Sweep timing reference and session IDs must be non-empty strings.")
        return AnalyzeSweep().execute(
            acquisition.recording_samples,
            stimulus,
            timing_reference_id=timing_reference_id,
            timing_session_id=timing_session_id,
            calibration=calibration,
        )
