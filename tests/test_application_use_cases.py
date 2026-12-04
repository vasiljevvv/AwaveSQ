import numpy as np
import pytest

from awavesq.application.use_cases.mmm import AnalyzeMmm, CreateMmmStimulus
from awavesq.core.calibration import CalibrationCurve
from awavesq.application.use_cases.sweep import CreateSweepStimulus
from awavesq.domain.measurement import MeasurementSettings, MmmSettings, SweepSettings


def test_analyze_mmm_use_case_applies_domain_settings() -> None:
    rng = np.random.default_rng(42)
    reference = rng.normal(0.0, 0.1, 48_000)
    settings = MmmSettings(
        acquisition=MeasurementSettings(sample_rate_hz=48_000),
        segment_length_samples=4096,
        hop_length_samples=2048,
        window_type="hann",
    )
    result = AnalyzeMmm().execute(reference * 0.5, reference, settings)
    assert result.segments_averaged > 0
    assert 1.0 <= result.effective_averages <= result.segments_averaged
    assert result.frequencies_hz.size == result.raw_response_db.size
    assert result.normalization_band_hz == (500.0, 1000.0)
    assert result.temporal_coherence.shape == result.frequencies_hz.shape
    assert result.coherence_valid_mask.shape == result.frequencies_hz.shape
    assert np.all(np.isnan(result.temporal_coherence[~result.coherence_valid_mask]))
    assert np.all(
        (result.temporal_coherence[result.coherence_valid_mask] >= 0.0)
        & (result.temporal_coherence[result.coherence_valid_mask] <= 1.0)
    )
    assert not result.coherence_valid_mask[0]
    assert np.any(result.coherence_valid_mask)
    assert result.input_clipped_fraction == 0.0
    assert result.reference_clipped_fraction == 0.0
    assert result.valid_mask.shape == result.frequencies_hz.shape
    assert result.valid_mask.all()
    assert result.resolution_confidence.shape == result.frequencies_hz.shape
    assert np.all((result.resolution_confidence >= 0.0) & (result.resolution_confidence <= 1.0))
    assert result.resolution_confidence[0] < result.resolution_confidence[-1]
    assert result.response_fft_bin_spacing_hz == pytest.approx(48_000 / 4_096)
    assert result.resolution_limited_below_hz > 100.0
    with pytest.raises(ValueError):
        result.temporal_coherence[0] = 0.0
    with pytest.raises(ValueError):
        result.coherence_valid_mask[0] = True


def test_create_sweep_stimulus_use_case_returns_metadata() -> None:
    stimulus = CreateSweepStimulus().execute(
        SweepSettings(
            sample_rate_hz=48_000,
            duration_seconds=0.5,
            start_frequency_hz=40.0,
            end_frequency_hz=18_000.0,
        )
    )
    assert stimulus.sample_rate == 48_000
    assert stimulus.audio.shape[1] == 2


def test_autoeq_use_case_returns_bounded_filter_recommendations() -> None:
    from awavesq.application.use_cases.autoeq import AnalyzeAutoEq
    from awavesq.core.target_curves import TargetCurve
    from awavesq.domain.autoeq import AutoEqSettings

    frequencies = np.geomspace(20.0, 20_000.0, 300)
    target = TargetCurve(np.geomspace(20.0, 20_000.0, 100), np.zeros(100))
    measured = np.zeros(300)
    measured += 4.0 * np.exp(-0.5 * (np.log2(frequencies / 1_000.0) / 0.25) ** 2)
    result = AnalyzeAutoEq().execute(
        frequencies, measured, target,
        AutoEqSettings(max_filters=2, smoothing_octaves=0.0),
    )
    assert len(result.filters) <= 2
    assert result.final_rms_error_db <= result.initial_rms_error_db


def test_build_dsp_profile_maps_autoeq_filters_and_headroom() -> None:
    from awavesq.application.use_cases.dsp_export import BuildDspProfile
    from awavesq.core.autoeq import AutoEqFilter, AutoEqResult
    from awavesq.core.filters import peaking_eq

    coefficients = peaking_eq(48_000, 1_000.0, -2.0, 1.1)
    autoeq = AutoEqResult(
        frequencies_hz=np.array([100.0, 1_000.0]),
        measured_smoothed_db=np.array([0.0, 2.0]),
        target_db=np.array([0.0, 0.0]),
        corrected_db=np.array([0.0, 0.0]),
        residual_db=np.array([0.0, 0.0]),
        filters=(AutoEqFilter(1_000.0, -2.0, 1.1, coefficients),),
        initial_rms_error_db=1.0,
        final_rms_error_db=0.1,
        peak_boost_db=1.5,
        recommended_preamp_db=-1.5,
        converged=True,
        optimizer_evaluations=20,
    )
    profile = BuildDspProfile().execute(
        profile_name="Front stage",
        channel_id="front_left",
        sample_rate_hz=48_000,
        autoeq=autoeq,
        delay_ms=3.25,
        polarity_inverted=True,
    )
    channel = profile.channels[0]
    assert channel.preamp_db == -1.5
    assert channel.delay_ms == 3.25
    assert channel.polarity_inverted
    assert len(channel.eq_bands) == 1
    assert channel.eq_bands[0].frequency_hz == 1_000.0



def test_analyze_sweep_use_case_rejects_missing_acoustic_reference() -> None:
    from awavesq.application.use_cases.sweep import AnalyzeSweep

    stimulus = CreateSweepStimulus().execute(
        SweepSettings(
            sample_rate_hz=48_000,
            duration_seconds=0.5,
            start_frequency_hz=40.0,
            end_frequency_hz=18_000.0,
        )
    )
    with pytest.raises(ValueError, match="Недостаточная достоверность временных маркеров"):
        AnalyzeSweep().execute(np.zeros(stimulus.audio.shape[0]), stimulus)


def test_autoeq_from_mmm_uses_validity_and_rejects_clipping() -> None:
    from awavesq.application.use_cases.autoeq import AnalyzeAutoEq
    from awavesq.core.target_curves import TargetCurve
    from awavesq.domain.autoeq import AutoEqSettings

    rng = np.random.default_rng(20261208)
    reference = rng.normal(0.0, 0.1, 48_000 * 2)
    settings = MmmSettings(
        segment_length_samples=4_096,
        hop_length_samples=2_048,
    )
    measurement = AnalyzeMmm().execute(0.5 * reference, reference, settings)
    target = TargetCurve(np.geomspace(20.0, 20_000.0, 300), np.zeros(300))
    with pytest.raises(ValueError, match="SNR preflight"):
        AnalyzeAutoEq().execute_from_mmm(
            measurement, target,
            AutoEqSettings(max_filters=2, smoothing_octaves=0.0),
        )

    from dataclasses import replace
    from awavesq.application.use_cases.noise_preflight import NoisePreflightResult
    from awavesq.core.noise import NoiseMarginResult

    noise_analysis = NoiseMarginResult(
        center_frequencies_hz=np.array([1_000.0, 2_000.0]),
        background_power=np.array([1e-8, 1e-8]),
        active_power=np.array([1e-5, 1e-5]),
        estimated_signal_power=np.array([1e-5 - 1e-8, 1e-5 - 1e-8]),
        margin_db=np.array([30.0, 31.0]),
        valid_mask=np.array([True, True]),
        passed_mask=np.array([True, True]),
        recommended_margin_db=30.0,
    )
    noise_preflight = NoisePreflightResult(
        analysis=noise_analysis,
        passed=True,
        required_margin_db=30.0,
        working_band_hz=(500.0, 4_000.0),
        valid_band_count=2,
        total_band_count=2,
        failed_center_frequencies_hz=(),
    )
    measurement = replace(measurement, noise_preflight_result=noise_preflight)
    result = AnalyzeAutoEq().execute_from_mmm(
        measurement, target,
        AutoEqSettings(max_filters=2, smoothing_octaves=0.0),
    )
    assert result.valid_mask is not None
    assert result.confidence_weights is not None
    assert np.count_nonzero(result.valid_mask) >= 16

    clipped = 0.5 * reference
    clipped[100] = 1.0
    clipped_result = AnalyzeMmm().execute(clipped, reference, settings)
    with pytest.raises(ValueError, match="клиппинг"):
        AnalyzeAutoEq().execute_from_mmm(
            clipped_result, target,
            AutoEqSettings(max_filters=2, smoothing_octaves=0.0),
        )


def test_mmm_result_rejects_inconsistent_coherence_and_quality_metadata() -> None:
    from dataclasses import replace

    rng = np.random.default_rng(20261209)
    reference = rng.normal(0.0, 0.1, 48_000)
    settings = MmmSettings(
        segment_length_samples=4_096,
        hop_length_samples=2_048,
    )
    result = AnalyzeMmm().execute(0.5 * reference, reference, settings)

    wrong_mask = np.zeros_like(result.coherence_valid_mask)
    with pytest.raises(ValueError, match="coherence validity mask"):
        replace(result, coherence_valid_mask=wrong_mask)

    with pytest.raises(ValueError, match="clipping fractions"):
        replace(result, input_clipped_fraction=1.5)

    wrong_response_mask = np.zeros_like(result.valid_mask)
    with pytest.raises(ValueError, match="validity mask"):
        replace(result, valid_mask=wrong_response_mask)


def test_mmm_calibration_range_is_carried_into_validity_mask() -> None:
    from awavesq.core.calibration import CalibrationCurve

    rng = np.random.default_rng(20261211)
    reference = rng.normal(0.0, 0.1, 48_000 * 2)
    calibration = CalibrationCurve(
        np.array([100.0, 1_000.0, 10_000.0]),
        np.array([0.0, 0.5, 1.0]),
        source="synthetic limited-range calibration",
    )
    result = AnalyzeMmm().execute(
        0.5 * reference,
        reference,
        MmmSettings(segment_length_samples=4_096, hop_length_samples=2_048),
        calibration=calibration,
    )
    outside_calibration = (
        (result.frequencies_hz < 100.0)
        | (result.frequencies_hz > 10_000.0)
    )
    assert np.count_nonzero(outside_calibration) > 0
    assert not result.valid_mask[outside_calibration].any()
    assert np.isnan(result.normalized_response_db[outside_calibration]).all()
    assert result.valid_mask.any()



def test_analyze_mmm_does_not_interpolate_coherence_across_unexcited_bands() -> None:
    rng = np.random.default_rng(20261213)
    reference_block = rng.standard_normal(8_192)
    spectrum = np.fft.rfft(reference_block)
    block_frequencies = np.fft.rfftfreq(reference_block.size, 1.0 / 48_000)
    spectrum[block_frequencies > 2_000.0] = 0.0
    reference_block = np.fft.irfft(spectrum, n=8_192)
    reference = np.tile(reference_block, 16)
    measured = 0.5 * reference
    result = AnalyzeMmm().execute(
        measured,
        reference,
        MmmSettings(
            segment_length_samples=8_192,
            hop_length_samples=4_096,
        ),
    )
    assert result.coherence_valid_mask.any()
    assert not result.coherence_valid_mask[
        result.frequencies_hz > 3_000.0
    ].any()
    assert np.isnan(
        result.temporal_coherence[~result.coherence_valid_mask]
    ).all()



def test_analyze_mmm_applies_calibration_without_extrapolating() -> None:
    rng = np.random.default_rng(20261204)
    reference = rng.normal(0.0, 0.1, 48_000 * 2)
    settings = MmmSettings(
        segment_length_samples=4_096,
        hop_length_samples=2_048,
    )
    calibration = CalibrationCurve(
        np.array([500.0, 1_000.0, 2_000.0]),
        np.array([1.0, 1.0, 1.0]),
        source="EM01-0deg.txt",
    )
    result = AnalyzeMmm().execute(
        reference * 0.5,
        reference,
        settings,
        calibration=calibration,
    )
    assert np.any(result.valid_mask)
    assert np.any(~result.valid_mask)
    assert result.valid_mask.shape == result.frequencies_hz.shape
    assert np.all(np.isfinite(result.normalized_response_db[result.valid_mask]))
    assert np.all(np.isnan(result.normalized_response_db[~result.valid_mask]))



@pytest.mark.parametrize(
    ("speaker_class", "expected_segments"),
    [
        ("wideband", 100),
        ("midrange", 80),
        ("midbass", 80),
        ("subwoofer", 50),
    ],
)
def test_create_mmm_stimulus_uses_speaker_class_capture_duration(
    speaker_class: str, expected_segments: int
) -> None:
    from awavesq.domain.measurement import mmm_capture_duration_seconds

    settings = MmmSettings()
    stimulus = CreateMmmStimulus().execute(settings, speaker_class=speaker_class)
    expected_duration = mmm_capture_duration_seconds(
        settings.acquisition.sample_rate_hz,
        settings.segment_length_samples,
        settings.hop_length_samples,
        expected_segments,
    )
    assert stimulus.recommended_segment_count == expected_segments
    assert stimulus.measurement_duration_seconds == pytest.approx(expected_duration)
    assert stimulus.period_duration_seconds == pytest.approx(
        settings.segment_length_samples / settings.acquisition.sample_rate_hz
    )


def test_create_mmm_stimulus_rejects_unknown_speaker_class() -> None:
    with pytest.raises(ValueError, match="speaker_class"):
        CreateMmmStimulus().execute(MmmSettings(), speaker_class="tweeter")
