"""Gap-free periodic stimulus block generation and DAC queue priming."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from awavesq.application.ports.audio import AudioPlaybackStream


class PeriodicStimulusFeeder:
    """Render a periodic mono stimulus into one selected output channel.

    The sample period is repeated by index, not by concatenating separately
    faded buffers. Blocks may cross period boundaries without an inserted gap.
    """

    def __init__(
        self,
        periodic_samples: np.ndarray,
        *,
        output_channels: int,
        active_channel: int,
    ) -> None:
        period = np.array(periodic_samples, dtype=np.float32, copy=True)
        if period.ndim != 1 or period.size < 1 or not np.isfinite(period).all():
            raise ValueError("Periodic stimulus must be a non-empty finite mono array.")
        if (
            isinstance(output_channels, bool)
            or not isinstance(output_channels, int)
            or output_channels < 1
        ):
            raise ValueError("Output channel count must be a positive integer.")
        if (
            isinstance(active_channel, bool)
            or not isinstance(active_channel, int)
            or not 0 <= active_channel < output_channels
        ):
            raise ValueError("Active output channel must exist in the configured output.")
        period.setflags(write=False)
        self._period = period
        self.output_channels = output_channels
        self.active_channel = active_channel
        self._frames_emitted = 0

    @property
    def period_length_samples(self) -> int:
        return int(self._period.size)

    @property
    def frames_emitted(self) -> int:
        return self._frames_emitted

    @property
    def completed_periods(self) -> int:
        return self._frames_emitted // self.period_length_samples

    def next_block(self, frame_count: int) -> np.ndarray:
        if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 1:
            raise ValueError("Playback block frame count must be a positive integer.")
        indices = (
            np.arange(frame_count, dtype=np.int64) + self._frames_emitted
        ) % self.period_length_samples
        mono = self._period[indices]
        output = np.zeros((frame_count, self.output_channels), dtype=np.float32)
        output[:, self.active_channel] = mono
        self._frames_emitted += frame_count
        return output


@dataclass(frozen=True, slots=True)
class PlaybackPrimeResult:
    blocks_queued: int
    frames_queued: int
    period_length_samples: int
    output_channels: int
    active_channel: int


class PrimePeriodicPlayback:
    """Queue several complete callback blocks before starting the DAC stream."""

    def execute(
        self,
        playback_stream: AudioPlaybackStream,
        feeder: PeriodicStimulusFeeder,
        *,
        block_size_frames: int,
        preload_blocks: int = 8,
    ) -> PlaybackPrimeResult:
        for name, value in (
            ("block_size_frames", block_size_frames),
            ("preload_blocks", preload_blocks),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        queued = 0
        for _ in range(preload_blocks):
            block = feeder.next_block(block_size_frames)
            status = playback_stream.write(block)
            if status:
                raise RuntimeError(
                    "Playback queue overrun while preloading the periodic stimulus; "
                    "the DAC stream was not started."
                )
            queued += block.shape[0]
        playback_stream.start()
        return PlaybackPrimeResult(
            blocks_queued=preload_blocks,
            frames_queued=queued,
            period_length_samples=feeder.period_length_samples,
            output_channels=feeder.output_channels,
            active_channel=feeder.active_channel,
        )
