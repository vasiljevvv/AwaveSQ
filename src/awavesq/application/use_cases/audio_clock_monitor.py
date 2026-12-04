"""Application bridge from timestamped USB ADC/DAC callbacks to clock diagnostics."""
from __future__ import annotations

from dataclasses import dataclass

from awavesq.application.ports.audio import AudioCaptureBlock, AudioPlaybackTimingBlock
from awavesq.core.audio_clock import (
    AudioClockDriftEstimator,
    ClockDomainComparison,
    ClockDriftEstimate,
    compare_clock_domains,
)


@dataclass(frozen=True, slots=True)
class AudioClockDiagnostics:
    capture: ClockDriftEstimate
    playback: ClockDriftEstimate
    comparison: ClockDomainComparison | None
    rejected_capture_blocks: int
    rejected_playback_blocks: int


class AudioClockMonitor:
    """Estimate ADC and DAC rates independently from clean callback observations.

    Overflowed/underflowed blocks and missing hardware timestamps are excluded.
    The two frame counters are never combined. A comparison is available only
    after both stream-specific fits meet the estimator's validity requirements.
    """

    def __init__(self, nominal_sample_rate_hz: int) -> None:
        self._capture = AudioClockDriftEstimator(nominal_sample_rate_hz)
        self._playback = AudioClockDriftEstimator(nominal_sample_rate_hz)
        self._rejected_capture = 0
        self._rejected_playback = 0

    def add_capture_block(self, block: AudioCaptureBlock) -> bool:
        if block.overflowed or block.adc_time_ns <= 0:
            self._rejected_capture += 1
            return False
        self._capture.add_observation(block.first_frame_index, block.adc_time_ns)
        return True

    def add_playback_block(self, block: AudioPlaybackTimingBlock) -> bool:
        if block.underflowed or block.dac_time_ns <= 0:
            self._rejected_playback += 1
            return False
        self._playback.add_observation(block.first_frame_index, block.dac_time_ns)
        return True

    def diagnostics(self) -> AudioClockDiagnostics:
        capture = self._capture.estimate()
        playback = self._playback.estimate()
        comparison = (
            compare_clock_domains(capture, playback)
            if capture.valid and playback.valid
            else None
        )
        return AudioClockDiagnostics(
            capture=capture,
            playback=playback,
            comparison=comparison,
            rejected_capture_blocks=self._rejected_capture,
            rejected_playback_blocks=self._rejected_playback,
        )
