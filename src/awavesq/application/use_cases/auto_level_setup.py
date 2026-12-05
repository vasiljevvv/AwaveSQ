"""Adaptive, measurement-led playback level setup for USB microphone sessions.

The use case never changes Windows endpoint volume or DSP gain. Hardware
microphone gain is explicitly reported as unavailable/unknown unless a future
backend exposes a verified control and read-back path.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import log10
from collections.abc import Callable

import numpy as np

from awavesq.application.use_cases.acoustic_preflight import (
    AcousticPreflightResult,
)


@dataclass(frozen=True, slots=True)
class AutoLevelChannelResult:
    output_channel: int
    playback_level_dbfs: float
    recording_peak_dbfs: float
    recording_rms_dbfs: float
    headroom_db: float
    snr_passed: bool
    valid_snr_bands: int
    total_snr_bands: int
    attempts: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.output_channel, bool)
            or not isinstance(self.output_channel, int)
            or self.output_channel < 0
        ):
            raise ValueError("Output channel must be a non-negative integer.")
        values = (
            self.playback_level_dbfs,
            self.recording_peak_dbfs,
            self.recording_rms_dbfs,
            self.headroom_db,
        )
        if not all(np.isfinite(value) for value in values):
            raise ValueError("Auto-level metrics must be finite.")
        if not -120.0 <= self.playback_level_dbfs <= 0.0:
            raise ValueError("Playback level must be in dBFS.")
        if not 1 <= self.attempts <= 7:
            raise ValueError("Attempt count must be between one and seven.")
        if not 0 <= self.valid_snr_bands <= self.total_snr_bands:
            raise ValueError("SNR band counts are inconsistent.")


@dataclass(frozen=True, slots=True)
class AutoLevelSetupResult:
    channels: tuple[AutoLevelChannelResult, ...]
    microphone_hardware_gain_status: str
    microphone_hardware_gain_db: float | None
    target_recording_peak_dbfs: float
    minimum_headroom_db: float

    def __post_init__(self) -> None:
        if not self.channels:
            raise ValueError("Auto-level setup requires at least one output channel.")
        if self.microphone_hardware_gain_status != "not_exposed":
            raise ValueError("Unverified microphone hardware-gain control must not be reported as available.")
        if self.microphone_hardware_gain_db is not None:
            raise ValueError("Hardware gain must remain unknown when the backend exposes no verified control.")
        if len({item.output_channel for item in self.channels}) != len(self.channels):
            raise ValueError("Output channels must be unique.")

    @property
    def passed(self) -> bool:
        return all(item.snr_passed and item.headroom_db >= self.minimum_headroom_db for item in self.channels)


class AutoLevelSetup:
    """Find the lowest safe test-signal level that satisfies SNR and ADC headroom."""

    def __init__(
        self,
        *,
        start_level_dbfs: float = -30.0,
        minimum_level_dbfs: float = -48.0,
        maximum_level_dbfs: float = -12.0,
        step_db: float = 6.0,
        target_peak_dbfs: float = -12.0,
        minimum_headroom_db: float = 6.0,
        maximum_recording_peak_dbfs: float = -6.0,
        maximum_attempts: int = 7,
    ) -> None:
        values = (
            start_level_dbfs, minimum_level_dbfs, maximum_level_dbfs,
            step_db, target_peak_dbfs, minimum_headroom_db,
            maximum_recording_peak_dbfs,
        )
        if not all(np.isfinite(value) for value in values):
            raise ValueError("Auto-level parameters must be finite.")
        if not minimum_level_dbfs <= start_level_dbfs <= maximum_level_dbfs <= 0.0:
            raise ValueError("Playback level bounds are inconsistent.")
        if step_db <= 0.0 or not 0.0 < minimum_headroom_db <= 24.0:
            raise ValueError("Step and headroom parameters are invalid.")
        if maximum_recording_peak_dbfs >= 0.0 or target_peak_dbfs >= 0.0:
            raise ValueError("Recording peak targets must be below digital full scale.")
        if isinstance(maximum_attempts, bool) or not 1 <= maximum_attempts <= 7:
            raise ValueError("maximum_attempts must be between one and seven.")
        self.start_level_dbfs = float(start_level_dbfs)
        self.minimum_level_dbfs = float(minimum_level_dbfs)
        self.maximum_level_dbfs = float(maximum_level_dbfs)
        self.step_db = float(step_db)
        self.target_peak_dbfs = float(target_peak_dbfs)
        self.minimum_headroom_db = float(minimum_headroom_db)
        self.maximum_recording_peak_dbfs = float(maximum_recording_peak_dbfs)
        self.maximum_attempts = maximum_attempts

    def execute(
        self,
        output_channels: tuple[int, ...],
        run_probe: Callable[[int, float], AcousticPreflightResult],
    ) -> AutoLevelSetupResult:
        """Run independent level searches; run_probe must open a fresh audio session."""
        if not output_channels or len(set(output_channels)) != len(output_channels):
            raise ValueError("At least one unique output channel is required.")
        if any(isinstance(ch, bool) or not isinstance(ch, int) or ch < 0 for ch in output_channels):
            raise ValueError("Output channel indices must be non-negative integers.")

        results: list[AutoLevelChannelResult] = []
        for channel in output_channels:
            level = self.start_level_dbfs
            accepted: AutoLevelChannelResult | None = None
            for attempt in range(1, self.maximum_attempts + 1):
                measurement = run_probe(channel, level)
                samples = np.asarray(measurement.active.measured_samples, dtype=np.float64)
                if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
                    raise RuntimeError("Auto-level probe returned invalid microphone samples.")
                peak = float(np.max(np.abs(samples)))
                if peak >= 1.0:
                    next_level = level - self.step_db
                    if next_level < self.minimum_level_dbfs:
                        break
                    level = next_level
                    continue
                peak_dbfs = 20.0 * log10(max(peak, 1e-12))
                rms = float(np.sqrt(np.mean(np.square(samples))))
                rms_dbfs = 20.0 * log10(max(rms, 1e-12))
                headroom = -peak_dbfs
                snr = measurement.noise
                snr_passed = bool(snr.passed)
                # Enforce both independent safety limits. A caller may request
                # more headroom than the absolute peak ceiling implies.
                safe_peak_limit_dbfs = min(
                    self.maximum_recording_peak_dbfs,
                    -self.minimum_headroom_db,
                )
                if peak_dbfs > safe_peak_limit_dbfs:
                    next_level = level - self.step_db
                elif not snr_passed or (
                    peak_dbfs < self.target_peak_dbfs - 3.0
                    and level < self.maximum_level_dbfs
                ):
                    next_level = level + self.step_db
                else:
                    accepted = AutoLevelChannelResult(
                        output_channel=channel,
                        playback_level_dbfs=level,
                        recording_peak_dbfs=peak_dbfs,
                        recording_rms_dbfs=rms_dbfs,
                        headroom_db=headroom,
                        snr_passed=True,
                        valid_snr_bands=int(snr.valid_band_count),
                        total_snr_bands=int(snr.total_band_count),
                        attempts=attempt,
                    )
                    break
                if next_level < self.minimum_level_dbfs or next_level > self.maximum_level_dbfs:
                    break
                level = next_level
            if accepted is None:
                raise RuntimeError(
                    f"Auto-level setup failed for output channel {channel}: "
                    "SNR or ADC headroom target was not achieved within safe test-signal limits. "
                    "Check cabin noise, microphone placement and hardware gain manually."
                )
            results.append(accepted)

        return AutoLevelSetupResult(
            channels=tuple(results),
            microphone_hardware_gain_status="not_exposed",
            microphone_hardware_gain_db=None,
            target_recording_peak_dbfs=self.target_peak_dbfs,
            minimum_headroom_db=self.minimum_headroom_db,
        )
