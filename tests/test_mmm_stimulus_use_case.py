import numpy as np

from awavesq.application.use_cases.mmm import CreateMmmStimulus
from awavesq.domain.measurement import MmmSettings, MeasurementSettings


def test_mmm_stimulus_is_one_exact_period_at_configured_peak_level() -> None:
    settings = MmmSettings()
    stimulus = CreateMmmStimulus().execute(settings)

    assert stimulus.sample_rate_hz == 48_000
    assert stimulus.periodic_samples.size == settings.segment_length_samples
    assert stimulus.period_duration_seconds == settings.segment_length_samples / 48_000
    assert stimulus.measurement_duration_seconds == settings.duration_seconds
    assert abs(
        20.0 * np.log10(np.max(np.abs(stimulus.periodic_samples)))
        - settings.acquisition.signal_level_dbfs
    ) < 0.05
    assert not stimulus.periodic_samples.flags.writeable


def test_mmm_stimulus_uses_user_selected_level_and_sample_rate() -> None:
    settings = MmmSettings(
        acquisition=MeasurementSettings(
            sample_rate_hz=48_000,
            signal_level_dbfs=-3.0,
        ),
        segment_length_samples=32_768,
    )
    stimulus = CreateMmmStimulus().execute(settings)
    assert stimulus.periodic_samples.size == 32_768
    assert abs(
        20.0 * np.log10(np.max(np.abs(stimulus.periodic_samples))) + 3.0
    ) < 0.05
