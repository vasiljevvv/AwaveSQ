from __future__ import annotations

import hashlib
from concurrent.futures import CancelledError
from threading import Event
from dataclasses import replace

import numpy as np
import pytest

from awavesq.application.ports.audio import (
    AudioCaptureBlock,
    AudioOutputDescriptor,
    AudioPlaybackTimingBlock,
    UsbMicrophoneDescriptor,
)
from awavesq.application.use_cases.audio_devices import MeasurementAudioSession
from awavesq.application.use_cases.periodic_acquisition import RunPeriodicAcquisition


class FakeCapture:
    def __init__(self, blocks):
        self.blocks = iter(blocks)
        self.diagnostics = type("Diagnostics", (), {
            "dropped_blocks": 0, "dropped_frames": 0, "malformed_blocks": 0
        })()

    def read_block(self, timeout_seconds=5.0):
        return next(self.blocks)

    def close(self):
        pass


class FakePlayback:
    def __init__(self):
        self.started = False
        self.finished = False
        self.blocks = []
        self.timing_blocks = []
        self.next_frame = 0
        self.emitted_blocks = 0
        self.sample_rate_hz = 48_000
        self.diagnostics = type("Diagnostics", (), {
            "dropped_input_blocks": 0, "dropped_input_frames": 0,
            "underrun_blocks": 0, "underrun_frames": 0, "dropped_timing_blocks": 0
        })()

    def _emit_timing(self, frames):
        count = int(frames.shape[0])
        first = self.next_frame
        dac_time = 1_000_000_000 + first * 1_000_000_000 // self.sample_rate_hz
        self.timing_blocks.append(AudioPlaybackTimingBlock(
            first_frame_index=first,
            frame_count=count,
            dac_time_ns=dac_time,
            stream_current_time_ns=max(1, dac_time - 1_000_000),
            callback_monotonic_ns=2_000_000_000 + first * 1_000_000_000 // self.sample_rate_hz,
            underflowed=False,
        ))
        self.next_frame += count

    def write(self, frames):
        block = np.array(frames, copy=True)
        self.blocks.append(block)
        if self.started:
            self._emit_timing(block)
        return 0

    def start(self):
        self.started = True
        while self.emitted_blocks < len(self.blocks):
            self._emit_timing(self.blocks[self.emitted_blocks])
            self.emitted_blocks += 1

    def finish(self):
        self.finished = True

    def read_timing_block(self, timeout_seconds=5.0):
        if not self.timing_blocks:
            raise TimeoutError("no queued callback timing")
        return self.timing_blocks.pop(0)

    def close(self):
        pass


def make_block(index: int, size: int = 8, *, overflow: bool = False):
    return AudioCaptureBlock(
        samples=np.full(size, index / 10, dtype=np.float32),
        first_frame_index=index * size,
        adc_time_ns=(index * size) * 1_000_000_000 // 48_000 + 1,
        stream_current_time_ns=(index * size) * 1_000_000_000 // 48_000 + 1,
        callback_monotonic_ns=index + 1,
        overflowed=overflow,
    )


def make_session(capture, playback):
    mic = UsbMicrophoneDescriptor(
        device_id="usb-mic", name="USB measurement mic",
        sample_rates_hz=(48_000,), input_channels=1,
        usb_transport_id=r"USB\VID_1234&PID_5678\SERIAL",
    )
    output = AudioOutputDescriptor(
        device_id="output", name="DSP output",
        sample_rates_hz=(48_000,), output_channels=2,
    )
    return MeasurementAudioSession(
        microphone=mic, output=output, sample_rate_hz=48_000,
        microphone_channel=0, output_channels=2,
        capture_stream=capture, playback_stream=playback,
    )


def test_periodic_acquisition_prerolls_then_captures_requested_frames():
    capture = FakeCapture([make_block(i) for i in range(5)])
    playback = FakePlayback()
    result = RunPeriodicAcquisition().execute(
        make_session(capture, playback),
        np.array([0.1, -0.1, 0.0, 0.05], dtype=np.float32),
        duration_seconds=16 / 48_000,
        block_size_frames=8,
        active_output_channel=1,
        preload_blocks=1,
        analog_gain_db=6.0,
        calibration_file_sha256="c" * 64,
        orientation_degrees=90,
    )
    assert playback.started
    assert playback.finished
    assert result.pre_roll_samples.size == 8
    assert result.measured_samples.size == 16
    assert result.capture_block_count == 2
    assert result.clock_diagnostics.capture.observation_count == 3
    assert result.microphone_device_id == "usb-mic"
    assert result.output_device_id == "output"
    assert result.microphone_channel == 0
    assert result.active_output_channel == 1
    assert result.output_channels == 2
    assert result.analog_gain_db == 6.0
    assert result.calibration_file_sha256 == "c" * 64
    assert result.orientation_degrees == 90
    assert result.periodic_stimulus_samples == 4
    assert result.periodic_stimulus_sha256 == hashlib.sha256(
        np.array([0.1, -0.1, 0.0, 0.05], dtype=np.float32).tobytes()
    ).hexdigest()
    assert result.actual_capture_duration_seconds == pytest.approx(16 / 48_000)
    assert np.all(playback.blocks[0][:, 0] == 0.0)
    np.testing.assert_allclose(playback.blocks[0][:, 1], [0.1, -0.1, 0.0, 0.05] * 2)


def test_periodic_acquisition_rejects_capture_overflow_before_playback():
    capture = FakeCapture([make_block(0, overflow=True)])
    playback = FakePlayback()
    with pytest.raises(RuntimeError, match="overflow"):
        RunPeriodicAcquisition().execute(
            make_session(capture, playback),
            np.ones(16, dtype=np.float32),
            duration_seconds=8 / 48_000,
            block_size_frames=8,
            active_output_channel=0,
        )
    assert not playback.started


def test_periodic_acquisition_queues_a_short_final_block_without_padding():
    capture = FakeCapture([make_block(i) for i in range(4)])
    playback = FakePlayback()
    result = RunPeriodicAcquisition().execute(
        make_session(capture, playback),
        np.array([0.2, -0.2, 0.0], dtype=np.float32),
        duration_seconds=12 / 48_000,
        block_size_frames=8,
        active_output_channel=0,
        preload_blocks=1,
    )
    assert result.measured_samples.size == 12
    assert result.capture_level_metrics.sample_count == 12
    assert result.capture_level_metrics.block_count == 2
    assert [block.shape[0] for block in playback.blocks] == [8, 4]
    assert sum(block.shape[0] for block in playback.blocks) == 12
    assert playback.finished



def test_periodic_acquisition_rejects_adc_frame_index_gap():
    capture = FakeCapture([make_block(0), make_block(2)])
    playback = FakePlayback()
    with pytest.raises(RuntimeError, match="frame-index discontinuity"):
        RunPeriodicAcquisition().execute(
            make_session(capture, playback),
            np.ones(16, dtype=np.float32),
            duration_seconds=8 / 48_000,
            block_size_frames=8,
            active_output_channel=0,
        )



def test_periodic_acquisition_rejects_adc_clipping_during_active_mmm_capture():
    clipped = replace(
        make_block(1),
        samples=np.ones(8, dtype=np.float32),
    )
    capture = FakeCapture([make_block(0), clipped])
    playback = FakePlayback()

    with pytest.raises(RuntimeError, match="ADC clipping detected"):
        RunPeriodicAcquisition().execute(
            make_session(capture, playback),
            np.ones(8, dtype=np.float32) * 0.1,
            duration_seconds=8 / 48_000,
            block_size_frames=8,
            active_output_channel=0,
        )
    assert playback.finished


def test_periodic_acquisition_rejects_clipped_preroll_before_playback():
    clipped_preroll = replace(
        make_block(0),
        samples=np.ones(8, dtype=np.float32),
    )
    playback = FakePlayback()

    with pytest.raises(RuntimeError, match="clipping detected during MMM pre-roll"):
        RunPeriodicAcquisition().execute(
            make_session(FakeCapture([clipped_preroll]), playback),
            np.ones(8, dtype=np.float32) * 0.1,
            duration_seconds=8 / 48_000,
            block_size_frames=8,
            active_output_channel=0,
        )
    assert not playback.started


def test_periodic_acquisition_rejects_capture_callback_loss_after_measurement():
    capture = FakeCapture([make_block(0), make_block(1)])
    capture.diagnostics.dropped_blocks = 1
    capture.diagnostics.dropped_frames = 8
    playback = FakePlayback()

    with pytest.raises(RuntimeError, match="USB capture callback loss detected"):
        RunPeriodicAcquisition().execute(
            make_session(capture, playback),
            np.ones(8, dtype=np.float32) * 0.1,
            duration_seconds=8 / 48_000,
            block_size_frames=8,
            active_output_channel=0,
            preload_blocks=1,
        )
    assert playback.started
    assert playback.finished


def test_periodic_acquisition_rejects_dac_underrun_diagnostic_after_measurement():
    capture = FakeCapture([make_block(0), make_block(1)])
    playback = FakePlayback()
    playback.diagnostics.underrun_blocks = 1
    playback.diagnostics.underrun_frames = 8

    with pytest.raises(RuntimeError, match="DAC callback loss detected"):
        RunPeriodicAcquisition().execute(
            make_session(capture, playback),
            np.ones(8, dtype=np.float32) * 0.1,
            duration_seconds=8 / 48_000,
            block_size_frames=8,
            active_output_channel=0,
            preload_blocks=1,
        )


def test_periodic_acquisition_cancellation_stops_playback_and_rejects_result():
    cancel = Event()

    class CancellingCapture(FakeCapture):
        def __init__(self, blocks):
            super().__init__(blocks)
            self.calls = 0

        def read_block(self, timeout_seconds=5.0):
            block = super().read_block(timeout_seconds)
            self.calls += 1
            if self.calls == 2:
                cancel.set()
                raise RuntimeError("simulated backend ADC timeout")
            return block

    capture = CancellingCapture([make_block(i) for i in range(4)])
    playback = FakePlayback()

    with pytest.raises(CancelledError, match="Periodic MMM acquisition cancelled"):
        RunPeriodicAcquisition().execute(
            make_session(capture, playback),
            np.ones(8, dtype=np.float32) * 0.1,
            duration_seconds=8 / 48_000,
            block_size_frames=8,
            active_output_channel=0,
            preload_blocks=1,
            cancel_event=cancel,
        )

    assert playback.started
    assert playback.finished
