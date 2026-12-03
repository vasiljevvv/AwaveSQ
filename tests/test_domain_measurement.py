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
