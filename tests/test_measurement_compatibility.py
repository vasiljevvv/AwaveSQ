from __future__ import annotations

import pytest

from awavesq.application.measurement_compatibility import (
    validate_mmm_compatibility,
    validate_sweep_compatibility,
)
from awavesq.application.ports.audio import AudioOutputDescriptor, UsbMicrophoneDescriptor
from awavesq.domain.measurement import MmmSettings, MeasurementSettings, SweepSettings


def em01() -> UsbMicrophoneDescriptor:
    return UsbMicrophoneDescriptor(
        device_id="em01",
        name="Eversolo EM-01",
        sample_rates_hz=(48_000,),
        input_channels=1,
        usb_transport_id=r"USB\VID_1234&PID_5678\EM01",
        manufacturer="Eversolo",
        product="EM-01",
        vendor_id=0x1234,
        product_id=0x5678,
        serial_number="EM01",
        default_sample_rate_hz=48_000,
        exclusive_mode_supported=True,
    )


def stereo_output() -> AudioOutputDescriptor:
    return AudioOutputDescriptor(
        device_id="dsp-out",
        name="USB DAC",
        sample_rates_hz=(44_100, 48_000, 96_000),
        output_channels=2,
    )


def test_em01_mmm_requires_native_48khz_and_warns_without_calibration() -> None:
    report = validate_mmm_compatibility(
        em01(),
        stereo_output(),
        MmmSettings(),
        calibration_loaded=False,
    )
    assert report.compatible
    assert any("calibration is not loaded" in warning for warning in report.warnings)


def test_em01_mmm_rejects_non_native_sample_rate() -> None:
    settings = MmmSettings(
        acquisition=MeasurementSettings(sample_rate_hz=44_100)
    )
    report = validate_mmm_compatibility(
        em01(), stereo_output(), settings, calibration_loaded=True
    )
    assert not report.compatible
    assert any("does not support 44100 Hz" in error for error in report.errors)


def test_em01_sweep_requires_stereo_output_and_native_48khz() -> None:
    mono_output = AudioOutputDescriptor(
        device_id="mono-out",
        name="Mono output",
        sample_rates_hz=(48_000,),
        output_channels=1,
    )
    report = validate_sweep_compatibility(
        em01(), mono_output, SweepSettings(), calibration_loaded=True
    )
    assert not report.compatible
    assert any("requires stereo playback" in error for error in report.errors)


def test_em01_sweep_rejects_sweep_above_calibrated_band() -> None:
    settings = SweepSettings(end_frequency_hz=21_000.0)
    report = validate_sweep_compatibility(
        em01(), stereo_output(), settings, calibration_loaded=True
    )
    assert not report.compatible
    assert any("ends at 20000 Hz" in error for error in report.errors)


def test_em01_sweep_is_compatible_at_native_rate_with_calibration_warning() -> None:
    report = validate_sweep_compatibility(
        em01(), stereo_output(), SweepSettings(), calibration_loaded=False
    )
    assert report.compatible
    assert any("calibration is not loaded" in warning for warning in report.warnings)



def test_em01_preflight_rejects_missing_wasapi_exclusive_mode() -> None:
    descriptor = em01()
    descriptor = UsbMicrophoneDescriptor(
        device_id=descriptor.device_id,
        name=descriptor.name,
        sample_rates_hz=descriptor.sample_rates_hz,
        input_channels=descriptor.input_channels,
        usb_transport_id=descriptor.usb_transport_id,
        manufacturer=descriptor.manufacturer,
        product=descriptor.product,
        vendor_id=descriptor.vendor_id,
        product_id=descriptor.product_id,
        serial_number=descriptor.serial_number,
        default_sample_rate_hz=descriptor.default_sample_rate_hz,
        exclusive_mode_supported=False,
    )
    report = validate_mmm_compatibility(
        descriptor, stereo_output(), MmmSettings(), calibration_loaded=True
    )
    assert not report.compatible
    assert any("WASAPI exclusive mode" in error for error in report.errors)



@pytest.mark.parametrize(
    "validator, settings",
    [
        (validate_mmm_compatibility, MmmSettings()),
        (validate_sweep_compatibility, SweepSettings()),
    ],
)
def test_preflight_warns_when_calibration_does_not_cover_full_em01_band(
    validator, settings
) -> None:
    report = validator(
        em01(),
        stereo_output(),
        settings,
        calibration_loaded=True,
        calibration_range_hz=(100.0, 10_000.0),
    )
    assert report.compatible
    assert any("Calibration file covers 100–10000 Hz only" in warning for warning in report.warnings)



def test_mmm_preflight_rejects_calibration_that_misses_normalization_band() -> None:
    report = validate_mmm_compatibility(
        em01(),
        stereo_output(),
        MmmSettings(),
        calibration_loaded=True,
        calibration_range_hz=(20.0, 400.0),
    )
    assert not report.compatible
    assert any("normalization band" in error for error in report.errors)



def test_sweep_preflight_warns_when_calibration_misses_sweep_band() -> None:
    report = validate_sweep_compatibility(
        em01(),
        stereo_output(),
        SweepSettings(),
        calibration_loaded=True,
        calibration_range_hz=(100.0, 10_000.0),
    )
    assert report.compatible
    assert any("the Sweep spans" in warning for warning in report.warnings)
