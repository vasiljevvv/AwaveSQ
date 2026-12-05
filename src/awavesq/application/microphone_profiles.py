"""Known USB measurement-microphone profiles and conservative model detection."""
from __future__ import annotations

from dataclasses import dataclass

from awavesq.application.ports.audio import UsbMicrophoneDescriptor


@dataclass(frozen=True, slots=True)
class UsbMicrophoneProfile:
    profile_id: str
    display_name: str
    native_sample_rate_hz: int
    native_bit_depth: int
    channels: int
    frequency_low_hz: float
    frequency_high_hz: float
    calibrated_tolerance_db: float | None
    omnidirectional: bool
    calibration_required: bool


EVERSOLO_EM01 = UsbMicrophoneProfile(
    profile_id="eversolo-em-01",
    display_name="Eversolo EM-01",
    native_sample_rate_hz=48_000,
    native_bit_depth=24,
    channels=1,
    frequency_low_hz=20.0,
    frequency_high_hz=20_000.0,
    calibrated_tolerance_db=1.0,
    omnidirectional=True,
    calibration_required=True,
)


def detect_usb_microphone_profile(
    device: UsbMicrophoneDescriptor,
) -> UsbMicrophoneProfile | None:
    """Identify a model only when its USB/endpoint strings contain explicit evidence.

    VID/PID alone is deliberately not hard-coded: the published EM-01
    specification/manual does not publish USB identifiers. A generic
    'USB Audio Device' endpoint therefore remains an unknown USB microphone.
    """
    identity = " ".join(
        value or ""
        for value in (device.name, device.manufacturer, device.product)
    ).casefold()
    compact = identity.replace("-", "").replace("_", "").replace(" ", "")
    if "eversolo" in identity and ("em-01" in identity or "em01" in compact):
        return EVERSOLO_EM01
    return None
