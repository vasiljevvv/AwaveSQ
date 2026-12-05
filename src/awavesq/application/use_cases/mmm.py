"""Typed application boundary for MMM analysis."""
from __future__ import annotations

from dataclasses import dataclass, replace
from concurrent.futures import CancelledError
from threading import Event
import hashlib
import math
from numbers import Real

import numpy as np

from awavesq.core.calibration import CalibrationCurve
from awavesq.application.use_cases.audio_devices import MeasurementAudioSession
from awavesq.application.use_cases.periodic_acquisition import (
    PeriodicAcquisitionResult,
    RunPeriodicAcquisition,
)
from awavesq.application.use_cases.noise_preflight import (
    CaptureAmbientNoise,
    NoiseCaptureMetadata,
    NoiseCaptureResult,
    NoisePreflightResult,
    RunNoisePreflight,
)
from awavesq.core.audio_clock import (
    build_periodic_reference_on_capture_timeline,
    estimate_alignment_uncertainty_samples,
)
from awavesq.core.mmm import (
    analyze_mmm_quality,
    analyze_mmm_recording,
    generate_periodic_pink_noise,
    estimate_effective_averages,
    reference_band_for_speaker,
    working_band_for_speaker,
)
from awavesq.domain.measurement import (
    MmmSettings,
    mmm_averaging_preset,
    mmm_capture_duration_seconds,
)


def _validate_required_mmm_noise_margin(value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Real, np.integer, np.floating)
    ):
        raise TypeError("Required MMM noise margin must be a real numeric value.")
    margin = float(value)
    if not math.isfinite(margin) or not 30.0 <= margin <= 60.0:
        raise ValueError("Required MMM noise margin must be in the range 30..60 dB.")
    return margin


@dataclass(frozen=True, slots=True)
class MmmAnalysisResult:
    frequencies_hz: np.ndarray
    valid_mask: np.ndarray
    resolution_confidence: np.ndarray
    raw_response_db: np.ndarray
    normalized_response_db: np.ndarray
    segments_averaged: int
    effective_averages: float
    normalization_band_hz: tuple[float, float]
    temporal_coherence: np.ndarray
    coherence_valid_mask: np.ndarray
    input_clipped_fraction: float
    reference_clipped_fraction: float
    quality_fft_bin_spacing_hz: float
    response_fft_bin_spacing_hz: float
    resolution_limited_below_hz: float
    noise_preflight_result: NoisePreflightResult | None = None

    def __post_init__(self) -> None:
        for name in ("frequencies_hz", "raw_response_db", "normalized_response_db", "temporal_coherence"):
            values = np.array(getattr(self, name), dtype=np.float64, copy=True)
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        if (
            self.frequencies_hz.ndim != 1
            or self.frequencies_hz.size < 1
            or not np.all(np.isfinite(self.frequencies_hz))
            or np.any(self.frequencies_hz <= 0.0)
            or np.any(np.diff(self.frequencies_hz) <= 0.0)
        ):
            raise ValueError("MMM frequency axis must be finite, positive and strictly increasing.")
        for name in ("raw_response_db", "normalized_response_db"):
            if getattr(self, name).shape != self.frequencies_hz.shape:
                raise ValueError(f"MMM {name} must match the frequency axis.")
        raw_mask = np.asarray(self.valid_mask)
        if raw_mask.dtype.kind != "b":
            raise TypeError("MMM validity mask must contain booleans.")
        mask = np.array(raw_mask, dtype=bool, copy=True)
        if (
            mask.shape != self.frequencies_hz.shape
            or np.any(mask & ~np.isfinite(self.raw_response_db))
            or not np.array_equal(mask, np.isfinite(self.normalized_response_db))
        ):
            raise ValueError("MMM validity mask must identify finite response values.")
        mask.setflags(write=False)
        object.__setattr__(self, "valid_mask", mask)
        coherence_values = self.temporal_coherence
        raw_coherence_mask = np.asarray(self.coherence_valid_mask)
        if raw_coherence_mask.dtype.kind != "b":
            raise TypeError("MMM coherence validity mask must contain booleans.")
        coherence_mask = np.array(raw_coherence_mask, dtype=bool, copy=True)
        if (
            coherence_mask.shape != self.frequencies_hz.shape
            or np.any(np.isinf(coherence_values))
            or not np.array_equal(coherence_mask, np.isfinite(coherence_values))
            or np.any(coherence_values[coherence_mask] < 0.0)
            or np.any(coherence_values[coherence_mask] > 1.0)
        ):
            raise ValueError("MMM coherence validity mask must identify finite coherence values in 0..1.")
        coherence_mask.setflags(write=False)
        object.__setattr__(self, "coherence_valid_mask", coherence_mask)
        if (
            not np.all(np.isfinite(self.normalized_response_db[mask]))
            or isinstance(self.segments_averaged, bool)
            or not isinstance(self.segments_averaged, int)
            or self.segments_averaged < 2
        ):
            raise ValueError("MMM response values or segment count are invalid.")
        if not np.isfinite(self.effective_averages) or not 1.0 <= self.effective_averages <= self.segments_averaged:
            raise ValueError("MMM effective average count must be within 1..segments_averaged.")
        fractions = (self.input_clipped_fraction, self.reference_clipped_fraction)
        if any(not np.isfinite(value) or not 0.0 <= value <= 1.0 for value in fractions):
            raise ValueError("MMM clipping fractions must be finite values in 0..1.")
        resolutions = (
            self.quality_fft_bin_spacing_hz,
            self.response_fft_bin_spacing_hz,
            self.resolution_limited_below_hz,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in resolutions):
            raise ValueError("MMM FFT resolution metadata must be finite and positive.")
        if (
            len(self.normalization_band_hz) != 2
            or not 0.0 < self.normalization_band_hz[0] < self.normalization_band_hz[1]
        ):
            raise ValueError("MMM normalization band is invalid.")
        resolution = np.array(self.resolution_confidence, dtype=np.float64, copy=True)
        if (
            resolution.shape != self.frequencies_hz.shape
            or not np.all(np.isfinite(resolution))
            or np.any(resolution < 0.0)
            or np.any(resolution > 1.0)
        ):
            raise ValueError("MMM resolution confidence must match the frequency axis and be in 0..1.")
        resolution.setflags(write=False)
        object.__setattr__(self, "resolution_confidence", resolution)
        if self.noise_preflight_result is not None:
            noise = self.noise_preflight_result
            if not isinstance(noise, NoisePreflightResult):
                raise TypeError("MMM noise preflight result must be NoisePreflightResult or None.")
            in_band = (
                (noise.analysis.center_frequencies_hz >= noise.working_band_hz[0])
                & (noise.analysis.center_frequencies_hz <= noise.working_band_hz[1])
            )
            if (
                not noise.passed
                or noise.required_margin_db < 30.0
                or noise.total_band_count < 1
                or noise.valid_band_count != noise.total_band_count
                or not np.any(in_band)
                or not np.all(noise.analysis.valid_mask[in_band])
                or not np.all(noise.analysis.passed_mask[in_band])
            ):
                raise ValueError("MMM analysis requires a passing noise preflight of at least 30 dB.")


@dataclass(frozen=True, slots=True)
class MmmStimulus:
    """One exact periodic pink-noise period plus the intended capture duration."""

    periodic_samples: np.ndarray
    sample_rate_hz: int
    level_dbfs_peak: float
    measurement_duration_seconds: float
    recommended_segment_count: int | None = None

    def __post_init__(self) -> None:
        samples = np.array(self.periodic_samples, dtype=np.float32, copy=True)
        if samples.ndim != 1 or samples.size < 1024 or not np.isfinite(samples).all():
            raise ValueError("MMM stimulus must be a finite mono periodic signal.")
        if self.sample_rate_hz < 8_000:
            raise ValueError("MMM stimulus sample rate is invalid.")
        if not np.isfinite(self.level_dbfs_peak) or not -30.0 <= self.level_dbfs_peak <= -0.1:
            raise ValueError("MMM stimulus peak level must be in -30..-0.1 dBFS.")
        if not np.isfinite(self.measurement_duration_seconds) or self.measurement_duration_seconds <= 0:
            raise ValueError("MMM measurement duration must be positive.")
        if self.recommended_segment_count is not None and (
            isinstance(self.recommended_segment_count, bool)
            or not isinstance(self.recommended_segment_count, int)
            or self.recommended_segment_count < 2
        ):
            raise ValueError("MMM recommended segment count must be an integer of at least two.")
        samples.setflags(write=False)
        object.__setattr__(self, "periodic_samples", samples)

    @property
    def period_duration_seconds(self) -> float:
        return self.periodic_samples.size / self.sample_rate_hz


class CreateMmmStimulus:
    """Create one seamless periodic pink-noise period for the acquisition layer to loop."""

    def execute(
        self, settings: MmmSettings, *, speaker_class: str | None = None
    ) -> MmmStimulus:
        rate = settings.acquisition.sample_rate_hz
        level = settings.acquisition.signal_level_dbfs
        period_duration = settings.segment_length_samples / rate
        samples = generate_periodic_pink_noise(
            rate,
            duration_seconds=period_duration,
            level_dbfs=level,
        )
        recommended_count = None
        capture_duration = settings.duration_seconds
        if speaker_class is not None:
            preset = mmm_averaging_preset(speaker_class)
            recommended_count = preset.recommended_segments
            capture_duration = mmm_capture_duration_seconds(
                rate,
                settings.segment_length_samples,
                settings.hop_length_samples,
                recommended_count,
            )
        return MmmStimulus(
            periodic_samples=samples,
            sample_rate_hz=rate,
            level_dbfs_peak=level,
            measurement_duration_seconds=capture_duration,
            recommended_segment_count=recommended_count,
        )

class AnalyzeMmm:
    """Coordinate validated settings and the pure MMM calculation."""

    def execute(
        self,
        measured_signal: np.ndarray,
        output_reference: np.ndarray,
        settings: MmmSettings,
        calibration: CalibrationCurve | None = None,
    ) -> MmmAnalysisResult:
        frequencies, raw, normalized, segments = analyze_mmm_recording(
            measured_signal,
            output_reference,
            settings.acquisition.sample_rate_hz,
            calibration=calibration,
            segment_length=settings.segment_length_samples,
            hop_length=settings.hop_length_samples,
            reference_band_hz=(
                settings.reference_band_low_hz,
                settings.reference_band_high_hz,
            ),
            window_type=settings.window_type,
        )
        quality = analyze_mmm_quality(
            measured_signal,
            output_reference,
            settings.acquisition.sample_rate_hz,
            coherence_window_samples=min(settings.segment_length_samples, 16_384),
        )
        # Never extrapolate temporal coherence outside the frequencies that
        # the quality FFT can actually resolve. In particular, a 4096-sample
        # window at 48 kHz cannot substantiate a 20 Hz coherence estimate.
        coherence = np.full(frequencies.shape, np.nan, dtype=np.float64)
        source_valid = (
            quality.coherence_valid_mask
            & np.isfinite(quality.temporal_coherence)
        )
        source_indices = np.flatnonzero(source_valid)
        # Interpolate only inside contiguous runs of valid excitation. Never
        # bridge an unexcited or under-noise frequency band.
        if source_indices.size >= 2:
            breaks = np.flatnonzero(np.diff(source_indices) > 1) + 1
            for run in np.split(source_indices, breaks):
                if run.size < 2:
                    continue
                source_f = quality.frequencies_hz[run]
                destination = (
                    (frequencies >= source_f[0])
                    & (frequencies <= source_f[-1])
                )
                coherence[destination] = np.interp(
                    np.log(frequencies[destination]),
                    np.log(source_f),
                    quality.temporal_coherence[run],
                )
        coherence_valid = np.isfinite(coherence)
        return MmmAnalysisResult(
            frequencies_hz=frequencies,
            valid_mask=np.isfinite(normalized),
            resolution_confidence=np.clip(
                frequencies
                * (2.0 ** (1.0 / 96.0) - 2.0 ** (-1.0 / 96.0))
                / (settings.acquisition.sample_rate_hz / settings.segment_length_samples),
                0.0,
                1.0,
            ),
            raw_response_db=raw,
            normalized_response_db=normalized,
            segments_averaged=segments,
            effective_averages=estimate_effective_averages(
                segments, settings.segment_length_samples, settings.hop_length_samples,
                settings.window_type,
            ),
            normalization_band_hz=(
                settings.reference_band_low_hz,
                settings.reference_band_high_hz,
            ),
            temporal_coherence=coherence,
            coherence_valid_mask=coherence_valid,
            input_clipped_fraction=quality.input_clipped_fraction,
            reference_clipped_fraction=quality.reference_clipped_fraction,
            quality_fft_bin_spacing_hz=quality.fft_bin_spacing_hz,
            response_fft_bin_spacing_hz=(
                settings.acquisition.sample_rate_hz / settings.segment_length_samples
            ),
            resolution_limited_below_hz=(
                (settings.acquisition.sample_rate_hz / settings.segment_length_samples)
                / (2.0 ** (1.0 / 96.0) - 2.0 ** (-1.0 / 96.0))
            ),
        )



@dataclass(frozen=True, slots=True)
class AcquiredMmmResult:
    """MMM analysis paired with the reconstructed ADC-domain output reference."""

    analysis: MmmAnalysisResult
    output_reference: np.ndarray
    clock_alignment_uncertainty_samples: float
    acquisition: PeriodicAcquisitionResult
    noise_preflight_result: NoisePreflightResult | None = None

    def __post_init__(self) -> None:
        reference = np.array(self.output_reference, dtype=np.float32, copy=True)
        if reference.ndim != 1 or not np.isfinite(reference).all():
            raise ValueError("Acquired MMM output reference must be finite and mono.")
        reference.setflags(write=False)
        object.__setattr__(self, "output_reference", reference)
        if (
            not np.isfinite(self.clock_alignment_uncertainty_samples)
            or self.clock_alignment_uncertainty_samples < 0.0
        ):
            raise ValueError("Clock alignment uncertainty must be finite and non-negative.")


class AnalyzeAcquiredMmm:
    """Run MMM only when the USB ADC/DAC sample timelines can be aligned."""

    def execute(
        self,
        acquisition: PeriodicAcquisitionResult,
        stimulus: MmmStimulus,
        settings: MmmSettings,
        calibration: CalibrationCurve | None = None,
        *,
        background_noise: NoiseCaptureResult | None = None,
        required_noise_margin_db: float = 30.0,
        working_band_hz: tuple[float, float] | None = None,
    ) -> AcquiredMmmResult:
        if background_noise is not None:
            required_noise_margin_db = _validate_required_mmm_noise_margin(
                required_noise_margin_db
            )
        if acquisition.capture_overflowed or acquisition.playback_underflowed:
            raise ValueError("MMM acquisition contains an ADC overflow or DAC underflow.")
        if acquisition.sample_rate_hz != settings.acquisition.sample_rate_hz:
            raise ValueError("MMM settings sample rate does not match the USB acquisition.")
        if stimulus.sample_rate_hz != acquisition.sample_rate_hz:
            raise ValueError("MMM stimulus sample rate does not match the USB acquisition.")
        stimulus_digest = hashlib.sha256(
            np.asarray(stimulus.periodic_samples, dtype=np.float32).tobytes()
        ).hexdigest()
        if (
            acquisition.periodic_stimulus_sha256 != stimulus_digest
            or acquisition.periodic_stimulus_samples != stimulus.periodic_samples.size
        ):
            raise ValueError("MMM stimulus does not match the exact periodic signal played during acquisition.")
        expected_frames = int(
            np.ceil(stimulus.measurement_duration_seconds * acquisition.sample_rate_hz)
        )
        if acquisition.measured_samples.size != expected_frames:
            raise ValueError("USB acquisition length does not match the MMM stimulus duration.")
        alignment = acquisition.clock_diagnostics.alignment
        if not alignment.valid:
            raise ValueError(
                "ADC/DAC sample timeline alignment is not accurate enough for MMM reference reconstruction."
            )
        output_reference = build_periodic_reference_on_capture_timeline(
            stimulus.periodic_samples,
            capture_first_frame_index=acquisition.measured_first_frame_index,
            capture_frame_count=acquisition.measured_samples.size,
            alignment=alignment,
        )
        noise_result = None
        if background_noise is not None:
            active_metadata = NoiseCaptureMetadata(
                microphone_device_id=acquisition.microphone_device_id,
                input_channel=acquisition.microphone_channel,
                sample_rate_hz=acquisition.sample_rate_hz,
                analog_gain_db=acquisition.analog_gain_db,
                calibration_file_sha256=acquisition.calibration_file_sha256,
                orientation_degrees=acquisition.orientation_degrees,
            )
            selected_band = working_band_hz or (
                20.0, min(20_000.0, acquisition.sample_rate_hz / 2.0)
            )
            noise_result = RunNoisePreflight().execute(
                background_noise.samples,
                acquisition.measured_samples,
                background_noise.metadata,
                active_metadata,
                working_band_hz=selected_band,
                required_margin_db=required_noise_margin_db,
                segment_length_samples=settings.segment_length_samples,
                hop_length_samples=settings.hop_length_samples,
            )
            if not noise_result.passed:
                raise ValueError(
                    "MMM ambient-noise preflight failed: "
                    f"{noise_result.valid_band_count}/{noise_result.total_band_count} "
                    "frequency bands met the required margin."
                )
        analysis = AnalyzeMmm().execute(
            acquisition.measured_samples,
            output_reference,
            settings,
            calibration,
        )
        if noise_result is not None:
            analysis = replace(analysis, noise_preflight_result=noise_result)
        if analysis.input_clipped_fraction > 0.0 or analysis.reference_clipped_fraction > 0.0:
            raise ValueError("Clipped ADC or DAC reference data cannot be accepted as a valid MMM result.")
        uncertainty = estimate_alignment_uncertainty_samples(
            acquisition.measured_first_frame_index,
            acquisition.measured_samples.size,
            alignment,
        )
        return AcquiredMmmResult(
            analysis=analysis,
            output_reference=output_reference,
            clock_alignment_uncertainty_samples=uncertainty,
            acquisition=acquisition,
            noise_preflight_result=noise_result,
        )


@dataclass(frozen=True, slots=True)
class MmmMeasurementRunResult:
    """Raw MMM acquisition plus an analysis accepted by the noise-quality gate."""

    acquisition: PeriodicAcquisitionResult
    analysis: MmmAnalysisResult | None
    noise_preflight_result: NoisePreflightResult | None
    working_band_hz: tuple[float, float]
    analysis_error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.acquisition, PeriodicAcquisitionResult):
            raise TypeError("MMM run acquisition must be a PeriodicAcquisitionResult.")
        if (
            not isinstance(self.working_band_hz, tuple)
            or len(self.working_band_hz) != 2
            or any(not np.isfinite(value) for value in self.working_band_hz)
            or self.working_band_hz[0] <= 0.0
            or self.working_band_hz[0] >= self.working_band_hz[1]
            or self.working_band_hz[1] > self.acquisition.sample_rate_hz / 2.0
        ):
            raise ValueError("MMM run working band must be finite and within Nyquist.")
        if self.noise_preflight_result is not None and not np.allclose(
            self.noise_preflight_result.working_band_hz,
            self.working_band_hz,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError("MMM run and noise-preflight working bands must match.")
        if self.analysis is not None and (
            self.noise_preflight_result is None
            or self.analysis.noise_preflight_result is not self.noise_preflight_result
        ):
            raise ValueError("Accepted MMM analysis must retain its exact passing SNR evidence.")
        if self.analysis is None:
            if not isinstance(self.analysis_error, str) or not self.analysis_error.strip():
                raise ValueError("A rejected MMM analysis must include its diagnostic.")
            if self.noise_preflight_result is not None:
                raise ValueError("A rejected MMM analysis cannot claim a passing noise result.")
        else:
            if not isinstance(self.analysis, MmmAnalysisResult):
                raise TypeError("MMM run analysis must be an MmmAnalysisResult or None.")
            if not isinstance(self.noise_preflight_result, NoisePreflightResult):
                raise ValueError("Accepted MMM analysis must retain its noise-preflight result.")
            if not self.noise_preflight_result.passed:
                raise ValueError("Accepted MMM analysis requires a passing noise-preflight result.")
            if self.analysis_error is not None:
                raise ValueError("Accepted MMM analysis cannot include an analysis error.")



class RunMmmMeasurement:
    """Capture a background baseline, acquire MMM, and enforce the SNR gate."""

    def execute(
        self,
        session: MeasurementAudioSession,
        settings: MmmSettings,
        calibration: CalibrationCurve | None = None,
        *,
        speaker_class: str = "wideband",
        active_output_channel: int = 0,
        block_size_frames: int = 1_024,
        analog_gain_db: float | None = None,
        calibration_file_sha256: str | None = None,
        orientation_degrees: int | None = None,
        background_duration_seconds: float = 5.0,
        required_noise_margin_db: float = 30.0,
        working_band_hz: tuple[float, float] | None = None,
        reference_band_hz: tuple[float, float] | None = None,
        speaker_acoustic_hpf_hz: float | None = None,
        speaker_acoustic_lpf_hz: float | None = None,
        cancel_event: Event | None = None,
    ) -> MmmMeasurementRunResult:
        required_noise_margin_db = _validate_required_mmm_noise_margin(
            required_noise_margin_db
        )
        working_band = (
            working_band_for_speaker(
                speaker_class,
                settings.acquisition.sample_rate_hz,
                speaker_acoustic_hpf_hz,
                speaker_acoustic_lpf_hz,
            )
            if working_band_hz is None else working_band_hz
        )
        if (
            not isinstance(working_band, tuple)
            or len(working_band) != 2
            or any(not np.isfinite(value) for value in working_band)
            or working_band[0] <= 0.0
            or working_band[0] >= working_band[1]
            or working_band[1] > settings.acquisition.sample_rate_hz / 2.0
        ):
            raise ValueError("MMM working band must be finite and within Nyquist.")
        if reference_band_hz is not None:
            reference_band = reference_band_hz
        elif (settings.reference_band_low_hz, settings.reference_band_high_hz) == (
            500.0, 1_000.0
        ):
            reference_band = reference_band_for_speaker(speaker_class)
        else:
            reference_band = (
                settings.reference_band_low_hz,
                settings.reference_band_high_hz,
            )
        if not isinstance(reference_band, tuple) or len(reference_band) != 2:
            raise ValueError("MMM reference band must contain exactly two frequency limits.")
        reference_low_hz = max(float(reference_band[0]), working_band[0])
        reference_high_hz = min(float(reference_band[1]), working_band[1])
        if reference_low_hz >= reference_high_hz:
            raise ValueError(
                "MMM normalization band does not overlap the selected speaker's working band; "
                "set a valid custom reference band."
            )
        settings = replace(
            settings,
            reference_band_low_hz=reference_low_hz,
            reference_band_high_hz=reference_high_hz,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("MMM measurement cancelled.")
        stimulus = CreateMmmStimulus().execute(settings, speaker_class=speaker_class)
        background = CaptureAmbientNoise().execute(
            session,
            duration_seconds=background_duration_seconds,
            block_size_frames=block_size_frames,
            analog_gain_db=analog_gain_db,
            calibration_file_sha256=calibration_file_sha256,
            orientation_degrees=orientation_degrees,
            cancel_event=cancel_event,
        )
        acquisition = RunPeriodicAcquisition().execute(
            session,
            stimulus.periodic_samples,
            duration_seconds=stimulus.measurement_duration_seconds,
            block_size_frames=block_size_frames,
            active_output_channel=active_output_channel,
            analog_gain_db=analog_gain_db,
            calibration_file_sha256=calibration_file_sha256,
            orientation_degrees=orientation_degrees,
            cancel_event=cancel_event,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("MMM measurement cancelled.")
        try:
            analyzed = AnalyzeAcquiredMmm().execute(
                acquisition,
                stimulus,
                settings,
                calibration,
                background_noise=background,
                required_noise_margin_db=required_noise_margin_db,
                working_band_hz=working_band,
            )
        except (ValueError, RuntimeError) as error:
            # Preserve the active raw capture even when clock, clipping or SNR
            # quality prevents an analysis from being accepted.
            return MmmMeasurementRunResult(
                acquisition=acquisition,
                analysis=None,
                noise_preflight_result=None,
                working_band_hz=working_band,
                analysis_error=str(error),
            )
        return MmmMeasurementRunResult(
            acquisition=acquisition,
            analysis=analyzed.analysis,
            noise_preflight_result=analyzed.noise_preflight_result,
            working_band_hz=working_band,
        )

