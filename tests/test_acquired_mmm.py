from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pytest

from awavesq.application.use_cases import mmm as mmm_use_cases
from awavesq.application.use_cases.audio_clock_monitor import AudioClockDiagnostics
from awavesq.application.use_cases.mmm import AnalyzeAcquiredMmm, CreateMmmStimulus, MmmStimulus
from awavesq.application.use_cases.periodic_acquisition import PeriodicAcquisitionResult
from awavesq.application.use_cases.noise_preflight import NoiseCaptureMetadata, NoiseCaptureResult
from awavesq.core.audio_clock import (
    AudioClockAlignment,
    ClockDriftEstimate,
    ClockTimelineEstimate,
)
from awavesq.domain.measurement import MmmSettings, MeasurementSettings, mmm_capture_duration_seconds


def _alignment(valid: bool = True) -> AudioClockAlignment:
    capture = ClockTimelineEstimate(
        48_000, 48_000.0, 1_000_000_000.0, 0.01, 0.01, 21, 5.0, valid, 0.01
    )
    playback = ClockTimelineEstimate(
        48_000, 48_000.0, 1_000_000_000.0, 0.01, 0.01, 21, 5.0, valid, 0.01
    )
    return AudioClockAlignment(
        capture, playback, 0.0, 0.1 if valid else float("inf"), valid, 0.01 if valid else float("inf")
    )


def _acquisition(
    samples: np.ndarray,
    stimulus: MmmStimulus,
    *,
    alignment_valid: bool = True,
) -> PeriodicAcquisitionResult:
    clock = ClockDriftEstimate(
        48_000, 48_000.0, 0.0, 0.01, 21, 5.0, True
    )
    diagnostics = AudioClockDiagnostics(
        capture=clock,
        playback=clock,
        comparison=None,
        alignment=_alignment(alignment_valid),
        rejected_capture_blocks=0,
        rejected_playback_blocks=0,
    )
    return PeriodicAcquisitionResult(
        measured_samples=samples,
        pre_roll_samples=np.zeros(512, dtype=np.float32),
        measured_first_frame_index=512,
        microphone_device_id="usb-em01",
        output_device_id="wasapi-dsp-output",
        microphone_channel=0,
        active_output_channel=1,
        output_channels=2,
        periodic_stimulus_sha256=hashlib.sha256(stimulus.periodic_samples.tobytes()).hexdigest(),
        periodic_stimulus_samples=stimulus.periodic_samples.size,
        capture_block_count=4,
        playback_timing_block_count=20,
        requested_duration_seconds=samples.size / 48_000,
        actual_capture_duration_seconds=samples.size / 48_000,
        sample_rate_hz=48_000,
        clock_diagnostics=diagnostics,
        capture_overflowed=False,
        playback_underflowed=False,
    )




def test_mmm_analysis_result_rejects_non_boolean_validity_masks() -> None:
    settings = MmmSettings(
        acquisition=MeasurementSettings(sample_rate_hz=48_000),
        segment_length_samples=1_024,
        hop_length_samples=1_024,
    )
    rng = np.random.default_rng(20261204)
    reference = rng.standard_normal(4_096).astype(np.float32)
    result = mmm_use_cases.AnalyzeMmm().execute(
        0.5 * reference, reference, settings
    )
    with pytest.raises(TypeError, match="validity mask must contain booleans"):
        replace(result, valid_mask=result.valid_mask.astype(np.uint8))
    with pytest.raises(TypeError, match="coherence validity mask must contain booleans"):
        replace(result, coherence_valid_mask=result.coherence_valid_mask.astype(np.uint8))


def test_acquired_mmm_reconstructs_reference_and_analyzes_measurement():
    settings = MmmSettings(
        acquisition=MeasurementSettings(sample_rate_hz=48_000, signal_level_dbfs=-12.0),
        duration_seconds=mmm_capture_duration_seconds(48_000, 1024, 512, 3),
        segment_length_samples=1024,
        hop_length_samples=512,
    )
    stimulus = CreateMmmStimulus().execute(settings)
    expected_reference = stimulus.periodic_samples[
        (np.arange(2048, dtype=np.int64) + 512) % 1024
    ]
    acquisition = _acquisition(expected_reference.copy(), stimulus)

    result = AnalyzeAcquiredMmm().execute(acquisition, stimulus, settings)

    np.testing.assert_allclose(result.output_reference, expected_reference, atol=1e-6)
    assert result.clock_alignment_uncertainty_samples == pytest.approx(0.1)
    assert result.acquisition.microphone_device_id == "usb-em01"
    assert result.acquisition.periodic_stimulus_sha256 == hashlib.sha256(
        stimulus.periodic_samples.tobytes()
    ).hexdigest()
    assert np.nanmedian(result.analysis.normalized_response_db) == pytest.approx(0.0, abs=1e-5)
    assert not result.output_reference.flags.writeable


def test_acquired_mmm_refuses_invalid_adc_dac_timeline_alignment():
    settings = MmmSettings(
        acquisition=MeasurementSettings(sample_rate_hz=48_000),
        duration_seconds=mmm_capture_duration_seconds(48_000, 1024, 512, 3),
        segment_length_samples=1024,
        hop_length_samples=512,
    )
    stimulus = CreateMmmStimulus().execute(settings)
    acquisition = _acquisition(np.ones(2048, dtype=np.float32), stimulus, alignment_valid=False)

    with pytest.raises(ValueError, match="not accurate enough"):
        AnalyzeAcquiredMmm().execute(acquisition, stimulus, settings)



def test_acquired_mmm_rejects_clipped_adc_samples():
    settings = MmmSettings(
        acquisition=MeasurementSettings(sample_rate_hz=48_000),
        duration_seconds=mmm_capture_duration_seconds(48_000, 1024, 512, 3),
        segment_length_samples=1024,
        hop_length_samples=512,
    )
    stimulus = CreateMmmStimulus().execute(settings)
    expected_reference = stimulus.periodic_samples[
        (np.arange(2048, dtype=np.int64) + 512) % 1024
    ]
    acquisition = _acquisition((expected_reference * 5.0).astype(np.float32), stimulus)

    with pytest.raises(ValueError, match="Clipped ADC or DAC reference"):
        AnalyzeAcquiredMmm().execute(acquisition, stimulus, settings)



def test_acquired_mmm_rejects_different_stimulus_than_played():
    settings = MmmSettings(
        acquisition=MeasurementSettings(sample_rate_hz=48_000),
        duration_seconds=mmm_capture_duration_seconds(48_000, 1024, 512, 3),
        segment_length_samples=1024,
        hop_length_samples=512,
    )
    played_stimulus = CreateMmmStimulus().execute(settings)
    substituted_stimulus = MmmStimulus(
        periodic_samples=played_stimulus.periodic_samples[::-1],
        sample_rate_hz=played_stimulus.sample_rate_hz,
        level_dbfs_peak=played_stimulus.level_dbfs_peak,
        measurement_duration_seconds=played_stimulus.measurement_duration_seconds,
    )
    acquisition = _acquisition(np.ones(2048, dtype=np.float32), played_stimulus)

    with pytest.raises(ValueError, match="exact periodic signal played"):
        AnalyzeAcquiredMmm().execute(acquisition, substituted_stimulus, settings)



@pytest.mark.parametrize(
    "required_margin_db",
    [0.0, 29.9, 60.1, float("nan"), True],
)
def test_run_mmm_measurement_rejects_invalid_noise_margin_before_capture(
    required_margin_db,
) -> None:
    settings = MmmSettings(
        acquisition=MeasurementSettings(sample_rate_hz=48_000),
    )
    with pytest.raises((TypeError, ValueError), match="MMM noise margin"):
        mmm_use_cases.RunMmmMeasurement().execute(
            None,
            settings,
            required_noise_margin_db=required_margin_db,
        )


def test_acquired_mmm_runs_noise_margin_gate_when_baseline_is_supplied():
    settings = MmmSettings(
        acquisition=MeasurementSettings(sample_rate_hz=48_000),
        duration_seconds=mmm_capture_duration_seconds(48_000, 1024, 512, 3),
        segment_length_samples=1024,
        hop_length_samples=512,
    )
    stimulus = CreateMmmStimulus().execute(settings)
    expected_reference = stimulus.periodic_samples[
        (np.arange(2048, dtype=np.int64) + 512) % 1024
    ]
    acquisition = _acquisition(expected_reference.copy(), stimulus)
    rng = np.random.default_rng(20261204)
    background = rng.normal(0.0, 1e-4, 4096).astype(np.float32)
    baseline = NoiseCaptureResult(
        samples=background,
        metadata=NoiseCaptureMetadata(
            microphone_device_id="usb-em01",
            input_channel=0,
            sample_rate_hz=48_000,
            analog_gain_db=0.0,
        ),
        first_frame_index=0,
        sample_count=background.size,
        block_count=4,
        duration_seconds=background.size / 48_000,
        clipped_fraction=0.0,
    )

    result = AnalyzeAcquiredMmm().execute(
        acquisition,
        stimulus,
        settings,
        background_noise=baseline,
        working_band_hz=(1_000.0, 8_000.0),
    )

    assert result.noise_preflight_result is not None
    assert result.noise_preflight_result.passed
    assert result.noise_preflight_result.required_margin_db == 30.0


def test_acquired_mmm_noise_gate_rejects_changed_calibration_or_orientation():
    settings = MmmSettings(
        acquisition=MeasurementSettings(sample_rate_hz=48_000),
        duration_seconds=mmm_capture_duration_seconds(48_000, 1024, 512, 3),
        segment_length_samples=1024,
        hop_length_samples=512,
    )
    stimulus = CreateMmmStimulus().execute(settings)
    acquisition = _acquisition(np.ones(2048, dtype=np.float32), stimulus)
    baseline = NoiseCaptureResult(
        samples=np.full(4096, 1e-4, dtype=np.float32),
        metadata=NoiseCaptureMetadata(
            microphone_device_id="usb-em01",
            input_channel=0,
            sample_rate_hz=48_000,
            analog_gain_db=0.0,
            orientation_degrees=90,
        ),
        first_frame_index=0,
        sample_count=4096,
        block_count=4,
        duration_seconds=4096 / 48_000,
        clipped_fraction=0.0,
    )

    with pytest.raises(ValueError, match="same USB microphone"):
        AnalyzeAcquiredMmm().execute(
            acquisition,
            stimulus,
            settings,
            background_noise=baseline,
            working_band_hz=(1_000.0, 8_000.0),
        )



def test_acquired_mmm_refuses_measurement_below_required_noise_margin():
    settings = MmmSettings(
        acquisition=MeasurementSettings(sample_rate_hz=48_000),
        duration_seconds=mmm_capture_duration_seconds(48_000, 1024, 512, 3),
        segment_length_samples=1024,
        hop_length_samples=512,
    )
    stimulus = CreateMmmStimulus().execute(settings)
    expected_reference = stimulus.periodic_samples[
        (np.arange(2048, dtype=np.int64) + 512) % 1024
    ]
    acquisition = _acquisition(expected_reference.copy(), stimulus)
    rng = np.random.default_rng(20261205)
    background = rng.normal(0.0, 0.1, 4096).astype(np.float32)
    baseline = NoiseCaptureResult(
        samples=background,
        metadata=NoiseCaptureMetadata(
            microphone_device_id="usb-em01",
            input_channel=0,
            sample_rate_hz=48_000,
            analog_gain_db=0.0,
        ),
        first_frame_index=0,
        sample_count=background.size,
        block_count=4,
        duration_seconds=background.size / 48_000,
        clipped_fraction=0.0,
    )

    with pytest.raises(ValueError, match="ambient-noise preflight failed"):
        AnalyzeAcquiredMmm().execute(
            acquisition,
            stimulus,
            settings,
            background_noise=baseline,
            working_band_hz=(1_000.0, 8_000.0),
        )


@pytest.mark.parametrize(
    ("background_level", "analysis_accepted"),
    [(1e-4, True), (0.1, False)],
)
def test_run_mmm_measurement_applies_noise_gate_and_preserves_raw_capture(
    monkeypatch, background_level: float, analysis_accepted: bool
) -> None:
    settings = MmmSettings(
        acquisition=MeasurementSettings(sample_rate_hz=48_000),
        duration_seconds=mmm_capture_duration_seconds(48_000, 1024, 512, 3),
        segment_length_samples=1024,
        hop_length_samples=512,
    )
    stimulus = CreateMmmStimulus().execute(settings)
    expected_reference = stimulus.periodic_samples[
        (np.arange(2048, dtype=np.int64) + 512) % 1024
    ]
    acquisition = _acquisition(expected_reference.copy(), stimulus)
    baseline = NoiseCaptureResult(
        samples=np.random.default_rng(20261204).normal(
            0.0, background_level, 4096
        ).astype(np.float32),
        metadata=NoiseCaptureMetadata(
            microphone_device_id="usb-em01",
            input_channel=0,
            sample_rate_hz=48_000,
            analog_gain_db=0.0,
        ),
        first_frame_index=0,
        sample_count=4096,
        block_count=4,
        duration_seconds=4096 / 48_000,
        clipped_fraction=0.0,
    )
    events: list[str] = []

    class FakeStimulusFactory:
        def execute(self, _settings, *, speaker_class):
            assert speaker_class == "wideband"
            events.append("stimulus")
            return stimulus

    class FakeBackgroundCapture:
        def execute(self, _session, **_kwargs):
            events.append("background")
            return baseline

    class FakeActiveAcquisition:
        def execute(self, _session, periodic_samples, **_kwargs):
            np.testing.assert_array_equal(periodic_samples, stimulus.periodic_samples)
            events.append("active")
            return acquisition

    monkeypatch.setattr(mmm_use_cases, "CreateMmmStimulus", FakeStimulusFactory)
    monkeypatch.setattr(mmm_use_cases, "CaptureAmbientNoise", FakeBackgroundCapture)
    monkeypatch.setattr(mmm_use_cases, "RunPeriodicAcquisition", FakeActiveAcquisition)

    result = mmm_use_cases.RunMmmMeasurement().execute(
        object(),
        settings,
        speaker_class="wideband",
        active_output_channel=1,
        block_size_frames=1024,
        working_band_hz=(500.0, 8_000.0),
    )

    assert events == ["stimulus", "background", "active"]
    assert result.acquisition is acquisition
    if analysis_accepted:
        assert result.analysis is not None
        assert result.noise_preflight_result is not None
        assert result.noise_preflight_result.passed
        assert result.analysis_error is None
    else:
        assert result.analysis is None
        assert result.noise_preflight_result is None
        assert "ambient-noise preflight failed" in result.analysis_error

