"""Application-level ambient-noise preflight with capture-provenance checks."""
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import CancelledError
from threading import Event
from numbers import Real

import numpy as np

from awavesq.application.use_cases.audio_devices import MeasurementAudioSession
from awavesq.core.noise import NoiseMarginResult, analyze_ambient_noise_margin


@dataclass(frozen=True, slots=True)
class NoiseCaptureMetadata:
    """Settings that must remain identical between background and active captures."""

    microphone_device_id: str
    input_channel: int
    sample_rate_hz: int
    analog_gain_db: float | None
    calibration_file_sha256: str | None = None
    orientation_degrees: int | None = None

    def __post_init__(self) -> None:
        if not self.microphone_device_id.strip():
            raise ValueError("A USB microphone device identity is required.")
        if isinstance(self.input_channel, bool) or not isinstance(self.input_channel, int) or self.input_channel < 0:
            raise ValueError("Input channel must be a non-negative integer.")
        if isinstance(self.sample_rate_hz, bool) or not isinstance(self.sample_rate_hz, int) or self.sample_rate_hz < 8_000:
            raise ValueError("Sample rate must be an integer of at least 8000 Hz.")
        if self.analog_gain_db is not None and (
            isinstance(self.analog_gain_db, (bool, np.bool_))
            or not isinstance(self.analog_gain_db, (Real, np.integer, np.floating))
            or not np.isfinite(self.analog_gain_db)
        ):
            raise ValueError("Analog gain must be a finite real number or unknown (None).")
        if isinstance(self.orientation_degrees, bool) or self.orientation_degrees not in (None, 0, 90, 180, 270):
            raise ValueError("Microphone orientation must be 0, 90, 180, 270 degrees or unknown.")
        if self.calibration_file_sha256 is not None and (
            not isinstance(self.calibration_file_sha256, str)
            or len(self.calibration_file_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.calibration_file_sha256)
        ):
            raise ValueError("Calibration file SHA-256 must be a lowercase hexadecimal digest.")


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



@dataclass(frozen=True, slots=True)
class NoiseCaptureResult:
    """Immutable ambient-noise capture with the exact settings needed for comparison."""

    samples: np.ndarray
    metadata: NoiseCaptureMetadata
    first_frame_index: int
    sample_count: int
    block_count: int
    duration_seconds: float
    clipped_fraction: float

    def __post_init__(self) -> None:
        samples = np.array(self.samples, dtype=np.float32, copy=True)
        if samples.ndim != 1 or samples.size != self.sample_count or not np.isfinite(samples).all():
            raise ValueError("Ambient-noise samples must be finite mono data matching sample_count.")
        for name, value, minimum in (
            ("first_frame_index", self.first_frame_index, 0),
            ("sample_count", self.sample_count, 1),
            ("block_count", self.block_count, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"Ambient-noise {name} is invalid.")
        if (
            isinstance(self.duration_seconds, (bool, np.bool_))
            or not isinstance(self.duration_seconds, (Real, np.integer, np.floating))
            or not np.isfinite(self.duration_seconds)
            or self.duration_seconds <= 0
        ):
            raise ValueError("Ambient-noise capture duration must be positive and finite.")
        if not np.isfinite(self.clipped_fraction) or not 0.0 <= self.clipped_fraction <= 1.0:
            raise ValueError("Ambient-noise clipping fraction must be in 0..1.")
        samples.setflags(write=False)
        object.__setattr__(self, "samples", samples)


class CaptureAmbientNoise:
    """Capture a clean, fixed-duration ambient-noise baseline from the selected USB mic."""

    def execute(
        self,
        session: MeasurementAudioSession,
        *,
        duration_seconds: float = 5.0,
        block_size_frames: int = 1_024,
        analog_gain_db: float | None = None,
        calibration_file_sha256: str | None = None,
        orientation_degrees: int | None = None,
        capture_timeout_seconds: float = 2.0,
        cancel_event: Event | None = None,
    ) -> NoiseCaptureResult:
        if not np.isfinite(duration_seconds) or duration_seconds < 1.0:
            raise ValueError("Ambient-noise capture must be at least one second.")
        if isinstance(block_size_frames, bool) or not isinstance(block_size_frames, int) or block_size_frames < 1:
            raise ValueError("block_size_frames must be a positive integer.")
        if not np.isfinite(capture_timeout_seconds) or capture_timeout_seconds <= 0:
            raise ValueError("capture_timeout_seconds must be positive and finite.")
        metadata = NoiseCaptureMetadata(
            microphone_device_id=session.microphone.device_id,
            input_channel=session.microphone_channel,
            sample_rate_hz=session.sample_rate_hz,
            analog_gain_db=analog_gain_db,
            calibration_file_sha256=calibration_file_sha256,
            orientation_degrees=orientation_degrees,
        )
        target = int(np.ceil(duration_seconds * session.sample_rate_hz))
        chunks: list[np.ndarray] = []
        first_frame = None
        expected_frame = None
        previous_adc_time = 0
        captured = 0
        blocks = 0
        while captured < target:
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Ambient-noise capture cancelled.")
            try:
                block = session.capture_stream.read_block(capture_timeout_seconds)
            except TimeoutError as timeout_error:
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError("Ambient-noise capture cancelled.") from timeout_error
                raise
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Ambient-noise capture cancelled.")
            if block.overflowed:
                raise RuntimeError("USB microphone overflow during ambient-noise preflight.")
            if block.samples.size != block_size_frames:
                raise RuntimeError("USB microphone callback block size changed during ambient-noise preflight.")
            if first_frame is None:
                first_frame = block.first_frame_index
                expected_frame = first_frame
            if block.first_frame_index != expected_frame:
                raise RuntimeError("USB microphone frame-index discontinuity during ambient-noise preflight.")
            if block.adc_time_ns <= previous_adc_time:
                raise RuntimeError("USB microphone ADC timestamps are not increasing during ambient-noise preflight.")
            previous_adc_time = block.adc_time_ns
            expected_frame += block.samples.size
            count = min(block.samples.size, target - captured)
            chunks.append(np.array(block.samples[:count], copy=True))
            captured += count
            blocks += 1

        diagnostics = getattr(session.capture_stream, "diagnostics", None)
        if diagnostics is not None and any(
            getattr(diagnostics, name, 0)
            for name in ("dropped_blocks", "dropped_frames", "malformed_blocks")
        ):
            raise RuntimeError("USB microphone callback loss during ambient-noise preflight.")
        samples = np.concatenate(chunks).astype(np.float32, copy=False)[:target]
        clipped = float(np.mean(np.abs(samples) >= 0.999))
        if clipped > 0.0:
            raise RuntimeError("Ambient-noise capture is clipped; reduce input gain and repeat.")
        return NoiseCaptureResult(
            samples=samples,
            metadata=metadata,
            first_frame_index=int(first_frame),
            sample_count=target,
            block_count=blocks,
            duration_seconds=target / session.sample_rate_hz,
            clipped_fraction=clipped,
        )
