"""Application-level ambient-noise preflight with capture-provenance checks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from awavesq.core.noise import NoiseMarginResult, analyze_ambient_noise_margin


@dataclass(frozen=True, slots=True)
class NoiseCaptureMetadata:
    """Settings that must remain identical between background and active captures."""

    microphone_device_id: str
    input_channel: int
    sample_rate_hz: int
    analog_gain_db: float
    calibration_file_sha256: str | None = None
    orientation_degrees: int | None = None

    def __post_init__(self) -> None:
        if not self.microphone_device_id.strip():
            raise ValueError("A USB microphone device identity is required.")
        if isinstance(self.input_channel, bool) or not isinstance(self.input_channel, int) or self.input_channel < 0:
            raise ValueError("Input channel must be a non-negative integer.")
        if isinstance(self.sample_rate_hz, bool) or not isinstance(self.sample_rate_hz, int) or self.sample_rate_hz < 8_000:
            raise ValueError("Sample rate must be an integer of at least 8000 Hz.")
        if not np.isfinite(self.analog_gain_db):
            raise ValueError("Analog gain must be finite.")
        if self.orientation_degrees not in (None, 0, 90, 180, 270):
            raise ValueError("Microphone orientation must be 0, 90, 180, 270 degrees or unknown.")


@dataclass(frozen=True, slots=True)
class NoisePreflightResult:
    analysis: NoiseMarginResult
    passed: bool
    required_margin_db: float
    working_band_hz: tuple[float, float]
    valid_band_count: int
    total_band_count: int
    failed_center_frequencies_hz: tuple[float, ...]


class RunNoisePreflight:
    """Compare background and active USB-mic captures only when provenance matches."""

    def execute(
        self,
        background_recording: np.ndarray,
        active_recording: np.ndarray,
        background_metadata: NoiseCaptureMetadata,
        active_metadata: NoiseCaptureMetadata,
        *,
        working_band_hz: tuple[float, float] = (20.0, 20_000.0),
        required_margin_db: float = 30.0,
        segment_length_samples: int = 65_536,
        hop_length_samples: int = 32_768,
    ) -> NoisePreflightResult:
        if background_metadata != active_metadata:
            raise ValueError(
                "Background and active captures must use the same USB microphone, "
                "channel, sample rate, analog gain, calibration file and orientation."
            )
        if (
            len(working_band_hz) != 2
            or not np.all(np.isfinite(working_band_hz))
            or not 0.0 < working_band_hz[0] < working_band_hz[1]
            or working_band_hz[1] > background_metadata.sample_rate_hz / 2.0
        ):
            raise ValueError("Working band must be finite, ordered and below Nyquist.")
        if not np.isfinite(required_margin_db) or not 0.0 < required_margin_db <= 60.0:
            raise ValueError("Required noise margin must be in the range (0, 60] dB.")

        analysis = analyze_ambient_noise_margin(
            background_recording,
            active_recording,
            background_metadata.sample_rate_hz,
            segment_length_samples=segment_length_samples,
            hop_length_samples=hop_length_samples,
            recommended_margin_db=required_margin_db,
        )
        in_band = (
            (analysis.center_frequencies_hz >= working_band_hz[0])
            & (analysis.center_frequencies_hz <= working_band_hz[1])
        )
        valid = in_band & analysis.valid_mask
        passed = in_band & analysis.passed_mask
        total = int(np.count_nonzero(in_band))
        valid_count = int(np.count_nonzero(valid))
        failed = tuple(
            float(value)
            for value in analysis.center_frequencies_hz[in_band & ~analysis.passed_mask]
        )
        return NoisePreflightResult(
            analysis=analysis,
            passed=total > 0 and valid_count == total and np.count_nonzero(passed) == total,
            required_margin_db=float(required_margin_db),
            working_band_hz=(float(working_band_hz[0]), float(working_band_hz[1])),
            valid_band_count=valid_count,
            total_band_count=total,
            failed_center_frequencies_hz=failed,
        )
