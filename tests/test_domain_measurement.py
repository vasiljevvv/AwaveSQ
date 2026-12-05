import pytest

from awavesq.domain.measurement import MeasurementSettings, MmmSettings


def test_default_measurement_settings_are_explicit_and_valid() -> None:
    settings = MeasurementSettings()
    assert settings.sample_rate_hz == 48_000
    assert settings.signal_level_dbfs == -12.0


def test_invalid_sample_rate_is_rejected() -> None:
    with pytest.raises(ValueError, match="sample_rate_hz"):
        MeasurementSettings(sample_rate_hz=4_000)


def test_invalid_mmm_reference_band_is_rejected() -> None:
    with pytest.raises(ValueError, match="reference band"):
        MmmSettings(reference_band_low_hz=1_000, reference_band_high_hz=500)


def test_settings_are_immutable() -> None:
    settings = MeasurementSettings()
    with pytest.raises((AttributeError, TypeError)):
        settings.sample_rate_hz = 96_000  # type: ignore[misc]


def test_measurement_settings_reject_non_integer_channel_indices() -> None:
    with pytest.raises(TypeError, match="input_channel"):
        MeasurementSettings(input_channel=1.5)  # type: ignore[arg-type]


def test_measurement_settings_reject_non_finite_level() -> None:
    with pytest.raises(ValueError, match="finite"):
        MeasurementSettings(signal_level_dbfs=float("nan"))


def test_mmm_settings_reject_non_finite_duration_and_band() -> None:
    with pytest.raises(ValueError, match="finite"):
        MmmSettings(duration_seconds=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        MmmSettings(reference_band_low_hz=float("nan"))


def test_sweep_settings_reject_invalid_channel_and_non_finite_values() -> None:
    from awavesq.domain.measurement import SweepSettings

    with pytest.raises(TypeError, match="sweep_channel"):
        SweepSettings(sweep_channel=True)
    with pytest.raises(ValueError, match="finite"):
        SweepSettings(duration_seconds=float("nan"))



def test_mmm_signal_level_domain_matches_supported_generator_range() -> None:
    with pytest.raises(ValueError, match="-30.0..-0.1 dBFS"):
        MeasurementSettings(signal_level_dbfs=-31.0)



def test_mmm_settings_require_two_complete_overlapping_frames() -> None:
    with pytest.raises(ValueError, match="two complete overlapping MMM frames"):
        MmmSettings(duration_seconds=1.0)
    # Exact minimum: one segment plus one hop at the configured sample rate.
    minimum = (65_536 + 4_096) / 48_000
    settings = MmmSettings(duration_seconds=minimum)
    assert settings.duration_seconds == pytest.approx(minimum)
