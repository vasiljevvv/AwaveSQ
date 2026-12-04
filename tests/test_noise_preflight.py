import numpy as np
import pytest

from awavesq.core.noise import analyze_ambient_noise_margin


def test_noise_preflight_reports_bandwise_margin_without_claiming_spl():
    sample_rate = 48_000
    sample_count = 262_144
    rng = np.random.default_rng(42)
    background = rng.normal(0.0, 1e-4, sample_count)
    test_signal = rng.normal(0.0, 1e-4 * 10 ** (30 / 20), sample_count)
    active = background + test_signal
    result = analyze_ambient_noise_margin(background, active, sample_rate)
    index = int(np.argmin(np.abs(result.center_frequencies_hz - 1_000.0)))
    assert result.valid_mask[index]
    assert result.margin_db[index] == pytest.approx(30.0, abs=1.5)
    assert result.passed_mask[index]
    assert not result.center_frequencies_hz.flags.writeable


def test_noise_preflight_marks_unexcited_or_unresolved_bands_invalid():
    silence = np.zeros(131_072, dtype=np.float64)
    result = analyze_ambient_noise_margin(silence, silence, 48_000)
    assert not result.valid_mask.any()
    assert not result.passed_mask.any()


def test_noise_preflight_rejects_non_mono_and_mismatched_invalid_inputs():
    with pytest.raises(ValueError, match="finite mono"):
        analyze_ambient_noise_margin(np.zeros((65_536, 2)), np.zeros(65_536), 48_000)
    with pytest.raises(ValueError, match="too short"):
        analyze_ambient_noise_margin(np.zeros(1024), np.zeros(1024), 48_000)


def test_noise_preflight_requires_positive_margin_threshold():
    samples = np.ones(65_536)
    with pytest.raises(ValueError, match="positive and finite"):
        analyze_ambient_noise_margin(samples, samples * 2, 48_000, recommended_margin_db=0)



def test_noise_preflight_use_case_requires_matching_capture_provenance():
    from awavesq.application.use_cases.noise_preflight import (
        NoiseCaptureMetadata,
        RunNoisePreflight,
    )

    sample_count = 262_144
    rng = np.random.default_rng(20261204)
    background = rng.normal(0.0, 1e-4, sample_count)
    signal = rng.normal(0.0, 1e-4 * 100.0, sample_count)
    active = background + signal
    metadata = NoiseCaptureMetadata(
        microphone_device_id="usb-em01-instance",
        input_channel=0,
        sample_rate_hz=48_000,
        analog_gain_db=0.0,
        calibration_file_sha256="a" * 64,
        orientation_degrees=90,
    )
    result = RunNoisePreflight().execute(
        background,
        active,
        metadata,
        metadata,
        working_band_hz=(100.0, 10_000.0),
        required_margin_db=30.0,
    )
    assert result.passed
    assert result.valid_band_count == result.total_band_count
    assert not result.failed_center_frequencies_hz


def test_noise_preflight_use_case_rejects_changed_gain_or_microphone():
    from dataclasses import replace

    from awavesq.application.use_cases.noise_preflight import (
        NoiseCaptureMetadata,
        RunNoisePreflight,
    )

    metadata = NoiseCaptureMetadata(
        microphone_device_id="usb-em01-instance",
        input_channel=0,
        sample_rate_hz=48_000,
        analog_gain_db=0.0,
    )
    changed = replace(metadata, analog_gain_db=6.0)
    samples = np.ones(65_536, dtype=np.float64)
    with pytest.raises(ValueError, match="same USB microphone"):
        RunNoisePreflight().execute(samples, samples * 2, metadata, changed)


def test_noise_preflight_use_case_fails_if_any_required_band_is_invalid():
    from awavesq.application.use_cases.noise_preflight import (
        NoiseCaptureMetadata,
        RunNoisePreflight,
    )

    metadata = NoiseCaptureMetadata(
        microphone_device_id="usb-em01-instance",
        input_channel=0,
        sample_rate_hz=48_000,
        analog_gain_db=0.0,
    )
    background = np.zeros(131_072, dtype=np.float64)
    active = np.zeros_like(background)
    result = RunNoisePreflight().execute(
        background,
        active,
        metadata,
        metadata,
        working_band_hz=(100.0, 10_000.0),
    )
    assert not result.passed
    assert result.valid_band_count == 0
    assert result.failed_center_frequencies_hz
