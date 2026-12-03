import numpy as np

from awavesq.application.use_cases.mmm import AnalyzeMmm
from awavesq.application.use_cases.sweep import CreateSweepStimulus
from awavesq.domain.measurement import MeasurementSettings, MmmSettings, SweepSettings


def test_analyze_mmm_use_case_applies_domain_settings() -> None:
    rng = np.random.default_rng(42)
    reference = rng.normal(0.0, 0.1, 48_000)
    settings = MmmSettings(
        acquisition=MeasurementSettings(sample_rate_hz=48_000),
        segment_length_samples=4096,
        hop_length_samples=2048,
    )
    result = AnalyzeMmm().execute(reference * 0.5, reference, settings)
    assert result.segments_averaged > 0
    assert result.frequencies_hz.size == result.raw_response_db.size
    assert result.normalization_band_hz == (500.0, 1000.0)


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
