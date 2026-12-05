from __future__ import annotations

import numpy as np
import pytest

from awavesq.application.use_cases.periodic_playback import (
    PeriodicStimulusFeeder,
    PrimePeriodicPlayback,
)


def test_periodic_stimulus_feeder_repeats_without_gaps_across_block_boundaries() -> None:
    feeder = PeriodicStimulusFeeder(
        np.array([0.1, 0.2, 0.3], dtype=np.float32),
        output_channels=2,
        active_channel=1,
    )
    first = feeder.next_block(5)
    second = feeder.next_block(4)
    np.testing.assert_allclose(
        first,
        [[0.0, 0.1], [0.0, 0.2], [0.0, 0.3], [0.0, 0.1], [0.0, 0.2]],
    )
    np.testing.assert_allclose(
        second,
        [[0.0, 0.3], [0.0, 0.1], [0.0, 0.2], [0.0, 0.3]],
    )
    assert feeder.frames_emitted == 9
    assert feeder.completed_periods == 3


def test_periodic_stimulus_feeder_rejects_invalid_channel_or_samples() -> None:
    with pytest.raises(ValueError, match="finite mono"):
        PeriodicStimulusFeeder(np.array([0.1, np.nan]), output_channels=2, active_channel=0)
    with pytest.raises(ValueError, match="Active output channel"):
        PeriodicStimulusFeeder(np.ones(8), output_channels=2, active_channel=2)


class FakePlayback:
    def __init__(self) -> None:
        self.blocks: list[np.ndarray] = []
        self.started = False
        self.fail_on_write: int | None = None

    def write(self, frames: np.ndarray) -> int:
        if self.fail_on_write is not None and len(self.blocks) == self.fail_on_write:
            return 1
        self.blocks.append(np.array(frames, copy=True))
        return 0

    def start(self) -> None:
        assert self.blocks
        self.started = True

    def read_timing_block(self, timeout_seconds: float = 5.0):
        raise NotImplementedError

    def close(self) -> None:
        pass


def test_prime_periodic_playback_queues_all_blocks_before_start() -> None:
    playback = FakePlayback()
    feeder = PeriodicStimulusFeeder(
        np.array([0.25, -0.25, 0.0], dtype=np.float32),
        output_channels=2,
        active_channel=0,
    )
    result = PrimePeriodicPlayback().execute(
        playback, feeder, block_size_frames=4, preload_blocks=5
    )
    assert playback.started
    assert len(playback.blocks) == 5
    assert result.blocks_queued == 5
    assert result.frames_queued == 20
    assert feeder.frames_emitted == 20
    concatenated = np.concatenate(playback.blocks, axis=0)
    np.testing.assert_allclose(concatenated[:, 1], 0.0)
    np.testing.assert_allclose(
        concatenated[:, 0],
        np.tile([0.25, -0.25, 0.0], 7)[:20],
    )


def test_prime_periodic_playback_does_not_start_after_queue_overrun() -> None:
    playback = FakePlayback()
    playback.fail_on_write = 2
    feeder = PeriodicStimulusFeeder(
        np.ones(16, dtype=np.float32),
        output_channels=1,
        active_channel=0,
    )
    with pytest.raises(RuntimeError, match="queue overrun"):
        PrimePeriodicPlayback().execute(
            playback, feeder, block_size_frames=4, preload_blocks=5
        )
    assert not playback.started
    assert len(playback.blocks) == 2
