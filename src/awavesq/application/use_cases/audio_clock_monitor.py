"""Application bridge from timestamped USB ADC/DAC callbacks to clock diagnostics."""
from __future__ import annotations

from dataclasses import dataclass

from awavesq.application.ports.audio import AudioCaptureBlock, AudioPlaybackTimingBlock
from awavesq.core.audio_clock import (
    AudioClockDriftEstimator,
    ClockDomainComparison,
    ClockDriftEstimate,
    AudioSampleTimelineEstimator,
    AudioClockAlignment,
    align_audio_clock_timelines,
    compare_clock_domains,
)


@dataclass(frozen=True, slots=True)
class AudioClockDiagnostics:
    capture: ClockDriftEstimate
    playback: ClockDriftEstimate
    comparison: ClockDomainComparison | None
    alignment: AudioClockAlignment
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
        self._capture_timeline = AudioSampleTimelineEstimator(nominal_sample_rate_hz)
        self._playback_timeline = AudioSampleTimelineEstimator(nominal_sample_rate_hz)
        self._rejected_capture = 0
        self._rejected_playback = 0

    def add_capture_block(self, block: AudioCaptureBlock) -> bool:
        if block.overflowed or block.adc_time_ns <= 0:
            self._rejected_capture += 1
            return False
        self._capture.add_observation(block.first_frame_index, block.adc_time_ns)
        sample_monotonic_ns = (
            block.callback_monotonic_ns
            + block.adc_time_ns
            - block.stream_current_time_ns
        )
        if sample_monotonic_ns > 0:
            self._capture_timeline.add_observation(
                block.first_frame_index, sample_monotonic_ns
            )
        return True

    def add_playback_block(self, block: AudioPlaybackTimingBlock) -> bool:
        if block.underflowed or block.dac_time_ns <= 0:
            self._rejected_playback += 1
            return False
        self._playback.add_observation(block.first_frame_index, block.dac_time_ns)
        sample_monotonic_ns = (
            block.callback_monotonic_ns
            + block.dac_time_ns
            - block.stream_current_time_ns
        )
        if sample_monotonic_ns > 0:
            self._playback_timeline.add_observation(
                block.first_frame_index, sample_monotonic_ns
            )
        return True

    def diagnostics(self) -> AudioClockDiagnostics:
        capture = self._capture.estimate()
        playback = self._playback.estimate()
        comparison = (
            compare_clock_domains(capture, playback)
            if capture.valid and playback.valid
            else None
        )
        alignment = align_audio_clock_timelines(
            self._capture_timeline.estimate(),
            self._playback_timeline.estimate(),
        )
        return AudioClockDiagnostics(
            capture=capture,
            playback=playback,
            comparison=comparison,
            alignment=alignment,
            rejected_capture_blocks=self._rejected_capture,
            rejected_playback_blocks=self._rejected_playback,
        )
