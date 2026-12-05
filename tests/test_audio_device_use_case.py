from __future__ import annotations

import pytest

from awavesq.application.ports.audio import AudioOutputDescriptor, UsbMicrophoneDescriptor
from awavesq.application.use_cases.audio_devices import OpenMeasurementAudioSession


class FakeStream:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeMicrophonePort:
    def __init__(self) -> None:
        self.device = UsbMicrophoneDescriptor(
            device_id="usb:mic",
            name="USB mic",
            sample_rates_hz=(48_000, 96_000),
            input_channels=1,
            usb_transport_id="USB\\VID_1234&PID_5678\\abc",
        )
        self.stream = FakeStream()
        self.open_args: dict[str, object] | None = None

    def list_microphones(self) -> tuple[UsbMicrophoneDescriptor, ...]:
        return (self.device,)

    def open_capture(self, device_id: str, **kwargs: object) -> FakeStream:
        self.open_args = {"device_id": device_id, **kwargs}
        return self.stream


class FakeOutputPort:
    def __init__(self, *, fail_open: bool = False) -> None:
        self.device = AudioOutputDescriptor(
            device_id="out:dsp",
            name="DSP output",
            sample_rates_hz=(48_000,),
            output_channels=2,
        )
        self.stream = FakeStream()
        self.fail_open = fail_open

    def list_outputs(self) -> tuple[AudioOutputDescriptor, ...]:
        return (self.device,)

    def open_playback(self, device_id: str, **kwargs: object) -> FakeStream:
        if self.fail_open:
            raise RuntimeError("playback open failed")
        return self.stream


def test_open_session_validates_and_opens_usb_input_and_separate_output() -> None:
    microphone = FakeMicrophonePort()
    output = FakeOutputPort()
    session = OpenMeasurementAudioSession(microphone, output).execute(
        microphone_id="usb:mic",
        output_id="out:dsp",
        sample_rate_hz=48_000,
        microphone_channel=0,
        output_channels=2,
        block_size_frames=512,
    )
    assert session.microphone.device_id == "usb:mic"
    assert session.output.device_id == "out:dsp"
    assert microphone.open_args == {
        "device_id": "usb:mic",
        "sample_rate_hz": 48_000,
        "channel": 0,
        "block_size_frames": 512,
    }
    session.close()
    session.close()
    assert microphone.stream.closed
    assert output.stream.closed


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"microphone_id": "built-in", "output_id": "out:dsp", "sample_rate_hz": 48_000}, "USB measurement microphone"),
        ({"microphone_id": "usb:mic", "output_id": "missing", "sample_rate_hz": 48_000}, "playback endpoint"),
        ({"microphone_id": "usb:mic", "output_id": "out:dsp", "sample_rate_hz": 44_100}, "sample rate"),
        ({"microphone_id": "usb:mic", "output_id": "out:dsp", "sample_rate_hz": 48_000, "microphone_channel": 1}, "channel"),
        ({"microphone_id": "usb:mic", "output_id": "out:dsp", "sample_rate_hz": 48_000, "output_channels": 3}, "channel count"),
    ],
)
def test_open_session_rejects_missing_or_unsupported_devices(kwargs: dict[str, object], message: str) -> None:
    use_case = OpenMeasurementAudioSession(FakeMicrophonePort(), FakeOutputPort())
    with pytest.raises(ValueError, match=message):
        use_case.execute(**kwargs)  # type: ignore[arg-type]


def test_output_open_failure_releases_already_opened_usb_microphone() -> None:
    microphone = FakeMicrophonePort()
    use_case = OpenMeasurementAudioSession(microphone, FakeOutputPort(fail_open=True))
    with pytest.raises(RuntimeError, match="playback open failed"):
        use_case.execute(
            microphone_id="usb:mic",
            output_id="out:dsp",
            sample_rate_hz=48_000,
        )
    assert microphone.stream.closed



def test_open_session_enforces_detected_em01_native_48khz_even_if_driver_lists_resampling() -> None:
    microphone = FakeMicrophonePort()
    microphone.device = UsbMicrophoneDescriptor(
        device_id="usb:em01",
        name="Eversolo EM-01",
        sample_rates_hz=(48_000, 96_000),
        input_channels=1,
        usb_transport_id=r"USB\VID_1234&PID_5678\SERIAL",
        manufacturer="Eversolo",
        product="EM-01",
        serial_number="SERIAL",
    )
    output = FakeOutputPort()
    output.device = AudioOutputDescriptor(
        device_id="out:dsp",
        name="DSP output",
        sample_rates_hz=(48_000, 96_000),
        output_channels=2,
    )
    use_case = OpenMeasurementAudioSession(microphone, output)
    with pytest.raises(ValueError, match="requires native 48000 Hz"):
        use_case.execute(
            microphone_id="usb:em01",
            output_id="out:dsp",
            sample_rate_hz=96_000,
        )


def test_measurement_session_cleanup_preserves_primary_error_and_can_retry() -> None:
    class CloseFailingOnceStream(FakeStream):
        def __init__(self, failure_message: str) -> None:
            super().__init__()
            self.failure_message = failure_message
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            if self.close_calls == 1:
                raise RuntimeError(self.failure_message)
            self.closed = True

    microphone = FakeMicrophonePort()
    output = FakeOutputPort()
    microphone.stream = CloseFailingOnceStream("capture close failure")
    output.stream = CloseFailingOnceStream("playback close failure")
    session = OpenMeasurementAudioSession(microphone, output).execute(
        microphone_id="usb:mic",
        output_id="out:dsp",
        sample_rate_hz=48_000,
    )

    with pytest.raises(RuntimeError, match="playback close failure") as error:
        session.close()

    assert not output.stream.closed
    assert not microphone.stream.closed
    assert any(
        "capture close failure" in note
        for note in getattr(error.value, "__notes__", [])
    )

    session.close()
    session.close()
    assert output.stream.closed
    assert microphone.stream.closed
    assert output.stream.close_calls == 2
    assert microphone.stream.close_calls == 2


def test_playback_open_error_is_preserved_when_capture_cleanup_fails() -> None:
    class CloseFailingStream(FakeStream):
        def close(self) -> None:
            raise OSError("secondary microphone close failure")

    microphone = FakeMicrophonePort()
    microphone.stream = CloseFailingStream()
    use_case = OpenMeasurementAudioSession(
        microphone, FakeOutputPort(fail_open=True)
    )

    with pytest.raises(RuntimeError, match="playback open failed") as error:
        use_case.execute(
            microphone_id="usb:mic",
            output_id="out:dsp",
            sample_rate_hz=48_000,
        )

    assert any(
        "secondary microphone close failure" in note
        for note in getattr(error.value, "__notes__", [])
    )
