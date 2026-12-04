"""Acoustic-path and ambient-noise preflight for MMM and Sweep.

The preflight first records the quiet cabin, then plays a low-level periodic
pink-noise probe through one explicitly selected output channel. It verifies
that the microphone capture has adequate bandwise SNR and preserves complete
USB ADC/DAC provenance. It does not identify which physical speaker produced
the sound; the operator must confirm the intended speaker is audible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from awavesq.application.use_cases.audio_devices import MeasurementAudioSession
from awavesq.application.use_cases.noise_preflight import (
    CaptureAmbientNoise,
    NoiseCaptureMetadata,
    NoiseCaptureResult,
    NoisePreflightResult,
    RunNoisePreflight,
)
from awavesq.application.use_cases.periodic_acquisition import (
    PeriodicAcquisitionResult,
    RunPeriodicAcquisition,
)
from awavesq.core.mmm import generate_periodic_pink_noise


@dataclass(frozen=True, slots=True)
class AcousticPreflightResult:
    """Immutable baseline, active probe and bandwise SNR decision."""

    background: NoiseCaptureResult
    active: PeriodicAcquisitionResult
    noise: NoisePreflightResult
    active_clipped_fraction: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.active_clipped_fraction) or not (
            0.0 <= self.active_clipped_fraction <= 1.0
        ):
            raise ValueError("Active clipping fraction must be finite and in 0..1.")
        if self.active_clipped_fraction > 0.0:
            raise ValueError("Clipped active probe cannot be accepted as a passing preflight.")

    @property
    def passed(self) -> bool:
        return self.noise.passed and self.active_clipped_fraction == 0.0


class RunAcousticPreflight:
    """Measure background noise, play a periodic probe, and evaluate bandwise SNR."""

    def __init__(
        self,
        *,
        capture_background: CaptureAmbientNoise | None = None,
        acquire_active: RunPeriodicAcquisition | None = None,
        compare_noise: RunNoisePreflight | None = None,
    ) -> None:
        self._capture_background = capture_background or CaptureAmbientNoise()
        self._acquire_active = acquire_active or RunPeriodicAcquisition()
        self._compare_noise = compare_noise or RunNoisePreflight()

    def execute(
        self,
        session: MeasurementAudioSession,
        *,
        active_output_channel: int,
        analog_gain_db: float | None = None,
        calibration_file_sha256: str | None = None,
        orientation_degrees: int | None = None,
        background_duration_seconds: float = 5.0,
        active_duration_seconds: float = 8.0,
        probe_level_dbfs: float = -30.0,
        required_margin_db: float = 30.0,
        working_band_hz: tuple[float, float] = (20.0, 20_000.0),
        block_size_frames: int = 1_024,
        segment_length_samples: int = 65_536,
        hop_length_samples: int = 32_768,
    ) -> AcousticPreflightResult:
        rate = session.sample_rate_hz
        if (
            isinstance(active_output_channel, bool)
            or not isinstance(active_output_channel, int)
            or not 0 <= active_output_channel < session.output_channels
        ):
            raise ValueError("Selected acoustic-preflight output channel is unavailable.")
        if (
            isinstance(probe_level_dbfs, (bool, np.bool_))
            or not np.isfinite(probe_level_dbfs)
            or not -60.0 <= probe_level_dbfs <= -12.0
        ):
            raise ValueError("Preflight probe level must be between -60 and -12 dBFS.")
        if (
            isinstance(segment_length_samples, bool)
            or not isinstance(segment_length_samples, int)
            or segment_length_samples < 1_024
            or isinstance(hop_length_samples, bool)
            or not isinstance(hop_length_samples, int)
            or not 1 <= hop_length_samples <= segment_length_samples
        ):
            raise ValueError("Preflight FFT segment and hop lengths are invalid.")
        if (
            len(working_band_hz) != 2
            or not np.all(np.isfinite(working_band_hz))
            or not 0.0 < working_band_hz[0] < working_band_hz[1] <= rate / 2.0
        ):
            raise ValueError("Preflight working band must be finite, ordered and below Nyquist.")
        if not np.isfinite(required_margin_db) or not 0.0 < required_margin_db <= 60.0:
            raise ValueError("Required preflight margin must be in (0, 60] dB.")
        if (
            not np.isfinite(background_duration_seconds)
            or background_duration_seconds < 1.0
            or not np.isfinite(active_duration_seconds)
            or active_duration_seconds < 1.0
        ):
            raise ValueError("Background and active preflight captures must each be at least one second.")
        if segment_length_samples > int(background_duration_seconds * rate):
            raise ValueError("Background capture is too short for the selected SNR FFT.")
        if segment_length_samples > int(active_duration_seconds * rate):
            raise ValueError("Active probe capture is too short for the selected SNR FFT.")

        background = self._capture_background.execute(
            session,
            duration_seconds=background_duration_seconds,
            block_size_frames=block_size_frames,
            analog_gain_db=analog_gain_db,
            calibration_file_sha256=calibration_file_sha256,
            orientation_degrees=orientation_degrees,
        )
        period = generate_periodic_pink_noise(
            rate,
            duration_seconds=segment_length_samples / rate,
            level_dbfs=probe_level_dbfs,
        )
        active = self._acquire_active.execute(
            session,
            period,
            duration_seconds=active_duration_seconds,
            block_size_frames=block_size_frames,
            active_output_channel=active_output_channel,
            analog_gain_db=analog_gain_db,
            calibration_file_sha256=calibration_file_sha256,
            orientation_degrees=orientation_degrees,
        )
        active_clipped = float(np.mean(np.abs(active.measured_samples) >= 0.999))
        if active_clipped > 0.0:
            raise RuntimeError(
                "Active acoustic preflight is clipped; reduce microphone input gain and repeat."
            )
        active_metadata = NoiseCaptureMetadata(
            microphone_device_id=active.microphone_device_id,
            input_channel=active.microphone_channel,
            sample_rate_hz=active.sample_rate_hz,
            analog_gain_db=active.analog_gain_db,
            calibration_file_sha256=active.calibration_file_sha256,
            orientation_degrees=active.orientation_degrees,
        )
        noise = self._compare_noise.execute(
            background.samples,
            active.measured_samples,
            background.metadata,
            active_metadata,
            working_band_hz=working_band_hz,
            required_margin_db=required_margin_db,
            segment_length_samples=segment_length_samples,
            hop_length_samples=hop_length_samples,
        )
        return AcousticPreflightResult(
            background=background,
            active=active,
            noise=noise,
            active_clipped_fraction=active_clipped,
        )
