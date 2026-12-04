"""Pre-flight compatibility checks for USB microphones and measurement modes."""
from __future__ import annotations

from dataclasses import dataclass

from awavesq.application.microphone_profiles import detect_usb_microphone_profile
from awavesq.application.ports.audio import AudioOutputDescriptor, UsbMicrophoneDescriptor
from awavesq.domain.measurement import MmmSettings, SweepSettings


@dataclass(frozen=True, slots=True)
class MeasurementCompatibilityReport:
    compatible: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


def validate_mmm_compatibility(
    microphone: UsbMicrophoneDescriptor,
    output: AudioOutputDescriptor,
    settings: MmmSettings,
    *,
    calibration_loaded: bool,
    calibration_range_hz: tuple[float, float] | None = None,
) -> MeasurementCompatibilityReport:
    errors: list[str] = []
    warnings: list[str] = []
    rate = settings.acquisition.sample_rate_hz
    channel = settings.acquisition.input_channel
    output_channel = settings.acquisition.output_channel
    profile = detect_usb_microphone_profile(microphone)

    if rate not in microphone.sample_rates_hz:
        errors.append(f"USB microphone does not support {rate} Hz.")
    if channel >= microphone.input_channels:
        errors.append(f"USB microphone has no input channel {channel}.")
    if rate not in output.sample_rates_hz:
        errors.append(f"Playback endpoint does not support {rate} Hz.")
    if output_channel >= output.output_channels:
        errors.append(f"Playback endpoint has no output channel {output_channel}.")
    if profile is not None and rate != profile.native_sample_rate_hz:
        errors.append(
            f"{profile.display_name} requires native {profile.native_sample_rate_hz} Hz capture."
        )
    if profile is not None and channel >= profile.channels:
        errors.append(f"{profile.display_name} exposes only {profile.channels} measurement channel.")
    if profile is not None and microphone.exclusive_mode_supported is False:
        errors.append(f"{profile.display_name} requires WASAPI exclusive mode, which is unavailable.")
    elif profile is not None and microphone.exclusive_mode_supported is None:
        warnings.append("WASAPI exclusive-mode support has not been verified for this microphone.")
    if profile is None:
        warnings.append("USB microphone model is not recognized; verify its specification and calibration manually.")
    if profile is not None and profile.calibration_required and not calibration_loaded:
        warnings.append(
            f"{profile.display_name} calibration is not loaded; do not use this result for AutoEQ."
        )
    if calibration_loaded and calibration_range_hz is not None:
        low, high = calibration_range_hz
        if profile is not None and (
            low > profile.frequency_low_hz or high < profile.frequency_high_hz
        ):
            warnings.append(
                f"Calibration file covers {low:g}–{high:g} Hz only; "
                f"{profile.frequency_low_hz:g}–{profile.frequency_high_hz:g} Hz is the full profile band."
            )
        if low > settings.reference_band_low_hz or high < settings.reference_band_high_hz:
            errors.append(
                f"MMM calibration must cover the {settings.reference_band_low_hz:g}–"
                f"{settings.reference_band_high_hz:g} Hz normalization band."
            )
    if settings.segment_length_samples / rate < 1.0:
        warnings.append("MMM analysis window is shorter than one second.")
    return MeasurementCompatibilityReport(not errors, tuple(errors), tuple(warnings))


def validate_sweep_compatibility(
    microphone: UsbMicrophoneDescriptor,
    output: AudioOutputDescriptor,
    settings: SweepSettings,
    *,
    calibration_loaded: bool,
    calibration_range_hz: tuple[float, float] | None = None,
) -> MeasurementCompatibilityReport:
    errors: list[str] = []
    warnings: list[str] = []
    rate = settings.sample_rate_hz
    profile = detect_usb_microphone_profile(microphone)

    if rate not in microphone.sample_rates_hz:
        errors.append(f"USB microphone does not support {rate} Hz.")
    if microphone.input_channels < 1:
        errors.append("USB measurement microphone has no capture channel.")
    if rate not in output.sample_rates_hz:
        errors.append(f"Playback endpoint does not support {rate} Hz.")
    if output.output_channels < 2:
        errors.append("Sweep requires stereo playback: sweep on L/R and timing markers on R.")
    if profile is not None and rate != profile.native_sample_rate_hz:
        errors.append(
            f"{profile.display_name} requires native {profile.native_sample_rate_hz} Hz capture."
        )
    if profile is not None and microphone.exclusive_mode_supported is False:
        errors.append(f"{profile.display_name} requires WASAPI exclusive mode, which is unavailable.")
    elif profile is not None and microphone.exclusive_mode_supported is None:
        warnings.append("WASAPI exclusive-mode support has not been verified for this microphone.")
    if profile is not None and settings.end_frequency_hz > profile.frequency_high_hz:
        errors.append(
            f"{profile.display_name} calibrated response ends at {profile.frequency_high_hz:g} Hz."
        )
    if profile is not None and settings.start_frequency_hz < profile.frequency_low_hz:
        warnings.append(
            f"{profile.display_name} published response starts at {profile.frequency_low_hz:g} Hz."
        )
    if profile is None:
        warnings.append("USB microphone model is not recognized; verify its specification and calibration manually.")
    if profile is not None and profile.calibration_required and not calibration_loaded:
        warnings.append(
            f"{profile.display_name} calibration is not loaded; do not use this result for AutoEQ."
        )
    if calibration_loaded and calibration_range_hz is not None:
        low, high = calibration_range_hz
        if low > settings.start_frequency_hz or high < settings.end_frequency_hz:
            warnings.append(
                f"Calibration file covers {low:g}–{high:g} Hz only; "
                f"the Sweep spans {settings.start_frequency_hz:g}–{settings.end_frequency_hz:g} Hz, "
                "so magnitude correction is unavailable outside the calibration range."
            )
        if profile is not None and (
            low > profile.frequency_low_hz or high < profile.frequency_high_hz
        ):
            warnings.append(
                f"Calibration file covers {low:g}–{high:g} Hz only; "
                f"{profile.frequency_low_hz:g}–{profile.frequency_high_hz:g} Hz is the full profile band."
            )
    if settings.marker_end_hz > (profile.frequency_high_hz if profile else rate / 2.0):
        errors.append("Sweep timing-marker band exceeds the microphone's supported response range.")
    return MeasurementCompatibilityReport(not errors, tuple(errors), tuple(warnings))
