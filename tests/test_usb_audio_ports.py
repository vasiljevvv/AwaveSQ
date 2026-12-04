from __future__ import annotations

import pytest

from awavesq.application.ports.audio import (
    AudioOutputDescriptor,
    AudioPlaybackTimingBlock,
    UsbMicrophoneDescriptor,
)


def test_usb_microphone_descriptor_preserves_identity_and_capabilities() -> None:
    device = UsbMicrophoneDescriptor(
        device_id="usb:vid_1234&pid_5678&serial_abc",
        name="USB Measurement Microphone",
        manufacturer="Example",
        product="Measurement Mic",
        vendor_id=0x1234,
        product_id=0x5678,
        serial_number="abc",
        sample_rates_hz=(44_100, 48_000, 96_000),
        input_channels=1,
        usb_transport_id="USB\\VID_1234&PID_5678\\abc",
        default_sample_rate_hz=48_000,
    )
    assert device.vendor_id == 0x1234
    assert device.product_id == 0x5678
    assert device.sample_rates_hz == (44_100, 48_000, 96_000)
    assert device.input_channels == 1
    assert isinstance(device.sample_rates_hz, tuple)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"device_id": "", "name": "Mic", "sample_rates_hz": (48_000,), "input_channels": 1},
        {"device_id": "usb:1", "name": "Mic", "sample_rates_hz": (), "input_channels": 1, "usb_transport_id": "USB\\VID_1234&PID_5678\\abc"},
        {"device_id": "usb:1", "name": "Mic", "sample_rates_hz": (48_000, 48_000), "input_channels": 1, "usb_transport_id": "USB\\VID_1234&PID_5678\\abc"},
        {"device_id": "usb:1", "name": "Mic", "sample_rates_hz": (48_000,), "input_channels": 0, "usb_transport_id": "USB\\VID_1234&PID_5678\\abc"},
        {"device_id": "usb:1", "name": "Mic", "sample_rates_hz": (48_000,), "input_channels": 1, "usb_transport_id": "USB\\VID_1234&PID_5678\\abc", "default_sample_rate_hz": 44_100},
        {"device_id": "usb:1", "name": "Mic", "sample_rates_hz": (48_000,), "input_channels": 1, "usb_transport_id": "USB\\VID_1234&PID_5678\\abc", "vendor_id": 0x10000},
    ],
)
def test_usb_microphone_descriptor_rejects_invalid_capabilities(kwargs: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        UsbMicrophoneDescriptor(**kwargs)  # type: ignore[arg-type]


def test_playback_descriptor_is_independent_from_usb_microphone() -> None:
    output = AudioOutputDescriptor(
        device_id="wasapi:default-output",
        name="Laptop audio output",
        sample_rates_hz=(44_100, 48_000),
        output_channels=2,
    )
    assert output.output_channels == 2
    assert output.device_id != "usb:measurement-microphone"



@pytest.mark.parametrize(
    "kwargs",
    [
        {"device_id": "", "name": "Output", "sample_rates_hz": (48_000,), "output_channels": 2},
        {"device_id": "out:1", "name": "Output", "sample_rates_hz": (), "output_channels": 2},
        {"device_id": "out:1", "name": "Output", "sample_rates_hz": (48_000, 48_000), "output_channels": 2},
        {"device_id": "out:1", "name": "Output", "sample_rates_hz": (48_000,), "output_channels": 0},
    ],
)
def test_audio_output_descriptor_rejects_invalid_capabilities(kwargs: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        AudioOutputDescriptor(**kwargs)  # type: ignore[arg-type]



def test_usb_microphone_requires_operating_system_transport_evidence() -> None:
    with pytest.raises(ValueError, match="USB transport evidence"):
        UsbMicrophoneDescriptor(
            device_id="endpoint:1",
            name="Unverified input",
            sample_rates_hz=(48_000,),
            input_channels=1,
            usb_transport_id="MMDEVAPI\\{endpoint-guid}",
        )



def test_usb_microphone_rejects_vid_pid_mismatch_with_pnp_evidence() -> None:
    with pytest.raises(ValueError, match="vendor ID"):
        UsbMicrophoneDescriptor(
            device_id="endpoint:1",
            name="USB microphone",
            sample_rates_hz=(48_000,),
            input_channels=1,
            usb_transport_id="USB\\VID_1234&PID_5678\\abc",
            vendor_id=0x4321,
            product_id=0x5678,
        )



def test_audio_playback_timing_block_validates_dac_callback_metadata() -> None:
    block = AudioPlaybackTimingBlock(
        first_frame_index=256,
        frame_count=256,
        dac_time_ns=1_000_000_000,
        stream_current_time_ns=999_000_000,
        callback_monotonic_ns=2_000_000_000,
        underflowed=False,
    )
    assert block.first_frame_index == 256
    assert block.dac_time_ns == 1_000_000_000


@pytest.mark.parametrize(
    "kwargs",
    [
        {"first_frame_index": -1},
        {"frame_count": 0},
        {"dac_time_ns": -1},
        {"stream_current_time_ns": -1},
        {"callback_monotonic_ns": -1},
        {"underflowed": 1},
    ],
)
def test_audio_playback_timing_block_rejects_invalid_metadata(kwargs: dict[str, object]) -> None:
    values: dict[str, object] = {
        "first_frame_index": 0,
        "frame_count": 256,
        "dac_time_ns": 1_000_000,
        "stream_current_time_ns": 1_000_000,
        "callback_monotonic_ns": 1_000_000,
        "underflowed": False,
    }
    values.update(kwargs)
    with pytest.raises((TypeError, ValueError)):
        AudioPlaybackTimingBlock(**values)  # type: ignore[arg-type]
