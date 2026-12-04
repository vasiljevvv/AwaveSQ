from __future__ import annotations

import numpy as np
import pytest

from awavesq.application.ports.audio import AudioCaptureBlock, AudioPlaybackTimingBlock
from awavesq.application.use_cases.audio_clock_monitor import AudioClockMonitor


def _capture(frame: int, timestamp_ns: int, *, overflowed: bool = False) -> AudioCaptureBlock:
    return AudioCaptureBlock(
        samples=np.ones(64, dtype=np.float32),
        first_frame_index=frame,
        adc_time_ns=timestamp_ns,
        stream_current_time_ns=timestamp_ns + 1_000_000,
        callback_monotonic_ns=timestamp_ns + 2_000_000,
        overflowed=overflowed,
    )


def _playback(frame: int, timestamp_ns: int, *, underflowed: bool = False) -> AudioPlaybackTimingBlock:
    return AudioPlaybackTimingBlock(
        first_frame_index=frame,
        frame_count=64,
        dac_time_ns=timestamp_ns,
        stream_current_time_ns=timestamp_ns + 1_000_000,
        callback_monotonic_ns=timestamp_ns + 2_000_000,
        underflowed=underflowed,
    )


def test_audio_clock_monitor_estimates_adc_and_dac_independently() -> None:
    monitor = AudioClockMonitor(48_000)
    capture_rate = 48_000 * (1.0 + 100e-6)
    playback_rate = 48_000 * (1.0 - 50e-6)
    for index in range(21):
        seconds = index * 0.25
        monitor.add_capture_block(
            _capture(round(seconds * capture_rate), round(seconds * 1e9))
        )
        monitor.add_playback_block(
            _playback(round(seconds * playback_rate), round(seconds * 1e9))
        )
    result = monitor.diagnostics()
    assert result.capture.valid
    assert result.playback.valid
    assert result.comparison is not None
    assert result.comparison.relative_drift_ppm == pytest.approx(150.0, abs=1.5)
    assert result.alignment.valid
    assert result.alignment.playback_frame_at_capture_frame_zero == pytest.approx(0.0, abs=0.1)


def test_audio_clock_monitor_excludes_overflow_and_underflow_blocks() -> None:
    monitor = AudioClockMonitor(48_000)
    assert not monitor.add_capture_block(_capture(0, 1_000_000_000, overflowed=True))
    assert not monitor.add_playback_block(_playback(0, 1_000_000_000, underflowed=True))
    result = monitor.diagnostics()
    assert result.rejected_capture_blocks == 1
    assert result.rejected_playback_blocks == 1
    assert result.comparison is None


def test_audio_clock_monitor_does_not_compare_until_both_fits_are_valid() -> None:
    monitor = AudioClockMonitor(48_000)
    for index in range(10):
        timestamp = index * 250_000_000
        monitor.add_capture_block(_capture(index * 12_000, timestamp + 1_000_000_000))
    result = monitor.diagnostics()
    assert result.capture.valid
    assert not result.playback.valid
    assert result.comparison is None



def test_audio_clock_monitor_estimates_relative_adc_dac_sample_origin():
    monitor = AudioClockMonitor(48_000)
    for index in range(21):
        seconds = index * 0.25
        timestamp = round((1.0 + seconds) * 1e9)
        frame = index * 12_000
        monitor.add_capture_block(_capture(frame, timestamp))
        # Playback frame zero occurred 5 ms before capture frame zero.
        monitor.add_playback_block(_playback(frame, timestamp - 5_000_000))
    alignment = monitor.diagnostics().alignment
    assert alignment.capture.valid
    assert alignment.playback.valid
    assert alignment.valid
    assert alignment.playback_frame_at_capture_frame_zero == pytest.approx(240.0, abs=0.2)
    assert alignment.origin_uncertainty_samples < 2.0
