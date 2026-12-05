from __future__ import annotations

from dataclasses import replace
from concurrent.futures import CancelledError
from threading import Event

import numpy as np
import pytest

from awavesq.application.ports.audio import (
    AudioCaptureBlock,
    AudioOutputDescriptor,
    AudioPlaybackTimingBlock,
    UsbMicrophoneDescriptor,
)
from awavesq.application.use_cases.audio_devices import MeasurementAudioSession
from awavesq.application.use_cases.sweep_acquisition import AnalyzeAcquiredSweep, RunSweepAcquisition
from awavesq.core.sweep import build_sweep_stimulus


class FakeCapture:
    def __init__(self, blocks):
        self.blocks = iter(blocks)
        self.diagnostics = type("Diagnostics", (), {
            "dropped_blocks": 0, "dropped_frames": 0, "malformed_blocks": 0
        })()

    def read_block(self, timeout_seconds=5.0):
        return next(self.blocks)


class FakePlayback:
    def __init__(self):
        self.started = False
        self.finished = False
        self.blocks = []
        self.timing_blocks = []
        self.next_frame = 0
        self.diagnostics = type("Diagnostics", (), {
            "dropped_input_blocks": 0, "dropped_input_frames": 0,
            "underrun_blocks": 0, "underrun_frames": 0, "dropped_timing_blocks": 0
        })()

    def _emit(self, frames):
        count = int(frames.shape[0])
        first = self.next_frame
        dac_time = 1_000_000_000 + first * 125_000
        self.timing_blocks.append(AudioPlaybackTimingBlock(
            first_frame_index=first,
            frame_count=count,
            dac_time_ns=dac_time,
            stream_current_time_ns=max(1, dac_time - 1_000_000),
            callback_monotonic_ns=2_000_000_000 + first * 125_000,
            underflowed=False,
        ))
        self.next_frame += count

    def write(self, frames):
        block = np.array(frames, dtype=np.float32, copy=True)
        self.blocks.append(block)
        if self.started:
            self._emit(block)
        return 0

    def start(self):
        self.started = True
        for block in self.blocks:
            self._emit(block)

    def finish(self):
        self.finished = True

    def read_timing_block(self, timeout_seconds=5.0):
        if not self.timing_blocks:
            raise TimeoutError("no DAC timing block")
        return self.timing_blocks.pop(0)


def make_block(index: int, block_size: int):
    first = index * block_size
    timestamp = 1_000_000_000 + first * 125_000 + 1
    return AudioCaptureBlock(
        samples=np.full(block_size, 0.001 * index, dtype=np.float32),
        first_frame_index=first,
        adc_time_ns=timestamp,
        stream_current_time_ns=timestamp,
        callback_monotonic_ns=2_000_000_000 + first * 125_000,
        overflowed=False,
    )


def make_session(capture, playback):
    mic = UsbMicrophoneDescriptor(
        device_id="usb-em01", name="Eversolo EM-01",
        sample_rates_hz=(8_000,), input_channels=1,
        usb_transport_id=r"USB\VID_1234&PID_5678\SERIAL",
    )
    output = AudioOutputDescriptor(
        device_id="dsp-output", name="WASAPI DSP output",
        sample_rates_hz=(8_000,), output_channels=2,
    )
    return MeasurementAudioSession(
        microphone=mic, output=output, sample_rate_hz=8_000,
        microphone_channel=0, output_channels=2,
        capture_stream=capture, playback_stream=playback,
    )


def make_stimulus():
    return build_sweep_stimulus(
        sample_rate=8_000,
        sweep_duration_seconds=0.25,
        start_frequency_hz=100.0,
        end_frequency_hz=3_000.0,
        sweep_level_dbfs=-18.0,
        marker_duration_seconds=0.008,
        marker_start_hz=1_000.0,
        marker_end_hz=3_500.0,
        marker_level_dbfs=-24.0,
        guard_seconds=0.02,
        tail_seconds=0.1,
        sweep_channel=0,
    )


def test_sweep_acquisition_plays_stereo_signal_and_records_post_roll():
    stimulus = make_stimulus()
    block_size = 256
    post_roll_frames = 800
    capture_target = stimulus.audio.shape[0] + post_roll_frames
    capture_blocks = int(np.ceil(capture_target / block_size))
    capture = FakeCapture([make_block(i, block_size) for i in range(capture_blocks + 1)])
    playback = FakePlayback()

    result = RunSweepAcquisition().execute(
        make_session(capture, playback),
        stimulus,
        block_size_frames=block_size,
        post_roll_seconds=0.1,
        preload_blocks=3,
    )

    assert playback.started and playback.finished
    assert result.pre_roll_samples.size == block_size
    assert result.recording_samples.size == capture_target
    assert result.capture_level_metrics.sample_count == capture_target
    assert result.capture_level_metrics.passed
    assert result.stimulus_frames == stimulus.audio.shape[0]
    assert result.post_roll_frames == post_roll_frames
    assert result.microphone_device_id == "usb-em01"
    assert result.output_device_id == "dsp-output"
    assert result.output_channel_map == (0, 1)
    assert result.playback_timing_block_count > 0
    assert result.clock_diagnostics.capture.observation_count >= 2
    assert result.clock_diagnostics.playback.observation_count >= 2

    rendered = np.concatenate(playback.blocks, axis=0)
    np.testing.assert_array_equal(rendered[:, :2], stimulus.audio)
    assert np.all(rendered[:, 2:] == 0.0) if rendered.shape[1] > 2 else True


def test_sweep_acquisition_rejects_mono_output_before_playback():
    stimulus = make_stimulus()
    capture = FakeCapture([make_block(0, 256)])
    playback = FakePlayback()
    session = make_session(capture, playback)
    session = MeasurementAudioSession(
        microphone=session.microphone,
        output=AudioOutputDescriptor(
            device_id="mono", name="Mono output",
            sample_rates_hz=(8_000,), output_channels=1,
        ),
        sample_rate_hz=8_000,
        microphone_channel=0,
        output_channels=1,
        capture_stream=capture,
        playback_stream=playback,
    )
    with pytest.raises(ValueError, match="stereo playback"):
        RunSweepAcquisition().execute(
            session, stimulus, block_size_frames=256, post_roll_seconds=0.1
        )
    assert not playback.started


def test_sweep_acquisition_rejects_adc_overflow():
    stimulus = make_stimulus()
    block_size = 256
    capture = FakeCapture([
        AudioCaptureBlock(
            samples=np.zeros(block_size, dtype=np.float32),
            first_frame_index=0,
            adc_time_ns=1,
            stream_current_time_ns=1,
            callback_monotonic_ns=1,
            overflowed=True,
        )
    ])
    playback = FakePlayback()
    with pytest.raises(RuntimeError, match="pre-roll"):
        RunSweepAcquisition().execute(
            make_session(capture, playback),
            stimulus,
            block_size_frames=block_size,
            post_roll_seconds=0.1,
        )
    assert not playback.started



def test_acquired_sweep_rejects_substituted_stimulus_before_analysis():
    stimulus = make_stimulus()
    block_size = 256
    post_roll_frames = 800
    capture_target = stimulus.audio.shape[0] + post_roll_frames
    capture_blocks = int(np.ceil(capture_target / block_size))
    capture = FakeCapture([make_block(i, block_size) for i in range(capture_blocks + 1)])
    acquisition = RunSweepAcquisition().execute(
        make_session(capture, FakePlayback()),
        stimulus,
        block_size_frames=block_size,
        post_roll_seconds=0.1,
        preload_blocks=3,
    )
    altered_audio = np.array(stimulus.audio, copy=True)
    altered_audio[0, 0] += 0.01
    substituted = replace(stimulus, audio=altered_audio)

    with pytest.raises(ValueError, match="exact stereo signal played"):
        AnalyzeAcquiredSweep().execute(
            acquisition,
            substituted,
            timing_reference_id="right-cdt-es02a",
            timing_session_id="session-001",
        )



def test_sweep_acquisition_rejects_adc_clipping_during_active_capture():
    stimulus = make_stimulus()
    block_size = 256
    clipped = replace(
        make_block(1, block_size),
        samples=np.ones(block_size, dtype=np.float32),
    )
    capture = FakeCapture([make_block(0, block_size), clipped])
    playback = FakePlayback()

    with pytest.raises(RuntimeError, match="ADC clipping detected"):
        RunSweepAcquisition().execute(
            make_session(capture, playback),
            stimulus,
            block_size_frames=block_size,
            post_roll_seconds=0.1,
            preload_blocks=3,
        )
    assert playback.finished


def test_sweep_acquisition_rejects_clipped_preroll_before_playback():
    stimulus = make_stimulus()
    block_size = 256
    clipped_preroll = replace(
        make_block(0, block_size),
        samples=np.ones(block_size, dtype=np.float32),
    )
    playback = FakePlayback()

    with pytest.raises(RuntimeError, match="clipping detected during Sweep pre-roll"):
        RunSweepAcquisition().execute(
            make_session(FakeCapture([clipped_preroll]), playback),
            stimulus,
            block_size_frames=block_size,
            post_roll_seconds=0.1,
        )
    assert not playback.started


def test_sweep_acquisition_rejects_capture_callback_loss_after_recording():
    stimulus = make_stimulus()
    block_size = 256
    post_roll_frames = 800
    capture_target = stimulus.audio.shape[0] + post_roll_frames
    capture_blocks = int(np.ceil(capture_target / block_size))
    capture = FakeCapture([make_block(i, block_size) for i in range(capture_blocks + 1)])
    capture.diagnostics.dropped_blocks = 1
    capture.diagnostics.dropped_frames = block_size
    playback = FakePlayback()

    with pytest.raises(RuntimeError, match="USB capture callback loss detected during Sweep"):
        RunSweepAcquisition().execute(
            make_session(capture, playback),
            stimulus,
            block_size_frames=block_size,
            post_roll_seconds=0.1,
            preload_blocks=3,
        )
    assert playback.started
    assert playback.finished


def test_sweep_acquisition_rejects_dac_underrun_diagnostic_after_recording():
    stimulus = make_stimulus()
    block_size = 256
    post_roll_frames = 800
    capture_target = stimulus.audio.shape[0] + post_roll_frames
    capture_blocks = int(np.ceil(capture_target / block_size))
    capture = FakeCapture([make_block(i, block_size) for i in range(capture_blocks + 1)])
    playback = FakePlayback()
    playback.diagnostics.underrun_blocks = 1
    playback.diagnostics.underrun_frames = block_size

    with pytest.raises(RuntimeError, match="DAC callback loss detected during Sweep"):
        RunSweepAcquisition().execute(
            make_session(capture, playback),
            stimulus,
            block_size_frames=block_size,
            post_roll_seconds=0.1,
            preload_blocks=3,
        )
    assert playback.started
    assert playback.finished


def test_sweep_acquisition_cancellation_stops_playback_and_rejects_result():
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

    stimulus = make_stimulus()
    block_size = 256
    capture = CancellingCapture([make_block(i, block_size) for i in range(5)])
    playback = FakePlayback()

    with pytest.raises(CancelledError, match="Sweep acquisition cancelled"):
        RunSweepAcquisition().execute(
            make_session(capture, playback),
            stimulus,
            block_size_frames=block_size,
            post_roll_seconds=0.1,
            preload_blocks=3,
            cancel_event=cancel,
        )

    assert playback.started
    assert playback.finished
