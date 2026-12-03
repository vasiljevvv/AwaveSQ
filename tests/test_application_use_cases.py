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
