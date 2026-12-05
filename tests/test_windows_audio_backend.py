from __future__ import annotations

import base64
import platform
import queue
import subprocess
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from awavesq.application.ports.audio import UsbMicrophoneDescriptor

from awavesq.infrastructure.windows_audio import (
    AudioBackendError,
    WindowsAudioBackend,
    _WindowsPnpEnumerator,
    _CaptureStream,
    _PlaybackStream,
    _PnpEndpoint,
    _extract_usb_serial_number,
    _portaudio_timestamp_ns,
)


class FakeStream:
    def __init__(self, *, raw: bytes = b"", overflow: bool = False, underflow: bool = False, callback: Any = None, channels: int = 1) -> None:
        self.raw = raw
        self.overflow = overflow
        self.underflow = underflow
        self.started = False
        self.closed = False
        self.written: bytes | None = None
        self.callback = callback
        self.channels = channels
        self.callback_repeats = 1
        self.output_callback_repeats = 2
        self.output_callback_repeats = 2
        self.callback_output: bytes | None = None
        self.callback_outputs: list[bytes] = []

    def start(self) -> None:
        if getattr(self, "start_error", None) is not None:
            raise self.start_error
        self.started = True
        if self.callback is not None:
            frames = len(self.raw) // (4 * self.channels)
            for _ in range(self.callback_repeats):
                callback_buffer = bytearray(self.raw)
                self.callback(
                    callback_buffer,
                    frames,
                    SimpleNamespace(
                        inputBufferAdcTime=1.0,
                        outputBufferDacTime=1.02,
                        currentTime=1.01,
                    ),
                    SimpleNamespace(
                        input_overflow=self.overflow,
                        output_underflow=self.underflow,
                    ),
                )
                self.callback_output = bytes(callback_buffer)
                self.callback_outputs.append(self.callback_output)

    def read(self, frames: int) -> tuple[bytes, bool]:
        return self.raw, self.overflow

    def write(self, frames: bytes) -> bool:
        self.written = frames
        return self.underflow

    def stop(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class FakeAudioApi:
    def __init__(self) -> None:
        self.devices = [
            {
                "name": "USB Measurement Mic",
                "max_input_channels": 2,
                "max_output_channels": 0,
                "default_samplerate": 48_000,
                "hostapi": 0,
            },
            {
                "name": "Laptop Speakers",
                "max_input_channels": 0,
                "max_output_channels": 2,
                "default_samplerate": 48_000,
                "hostapi": 0,
            },
            {
                "name": "Built-in Microphone",
                "max_input_channels": 1,
                "max_output_channels": 0,
                "default_samplerate": 48_000,
                "hostapi": 0,
            },
        ]
        self.streams: list[FakeStream] = []
        self.reject_rates: set[int] = set()
        self.reject_exclusive = False
        self.reject_shared = False
        self.input_stream_error: Exception | None = None
        self.input_start_error: Exception | None = None
        self.callback_repeats = 1
        self.output_callback_repeats = 2

    def query_devices(self) -> list[dict[str, Any]]:
        return self.devices

    def query_hostapis(self) -> list[dict[str, Any]]:
        return [{"name": "Windows WASAPI"}, {"name": "MME"}]

    def WasapiSettings(self, *, exclusive: bool = False) -> tuple[str, bool]:
        return ("wasapi", exclusive)

    def check_input_settings(self, **kwargs: Any) -> None:
        if kwargs["samplerate"] in self.reject_rates:
            raise ValueError("unsupported rate")
        if kwargs.get("extra_settings") == ("wasapi", True) and self.reject_exclusive:
            raise ValueError("exclusive mode unavailable")
        if kwargs.get("extra_settings") != ("wasapi", True) and self.reject_shared:
            raise ValueError("shared mode unavailable")

    def check_output_settings(self, **kwargs: Any) -> None:
        if kwargs["samplerate"] in self.reject_rates:
            raise ValueError("unsupported rate")

    def RawInputStream(self, **kwargs: Any) -> FakeStream:
        if self.input_stream_error is not None:
            raise self.input_stream_error
        stream = FakeStream(
            raw=np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32).tobytes(),
            overflow=True,
            callback=kwargs.get("callback"),
            channels=kwargs.get("channels", 1),
        )
        stream.start_error = self.input_start_error
        stream.callback_repeats = self.callback_repeats
        self.streams.append(stream)
        return stream

    def RawOutputStream(self, **kwargs: Any) -> FakeStream:
        channels = kwargs.get("channels", 1)
        raw = np.zeros((2, channels), dtype=np.float32).tobytes()
        stream = FakeStream(
            raw=raw,
            underflow=False,
            callback=kwargs.get("callback"),
            channels=channels,
        )
        stream.callback_repeats = self.output_callback_repeats
        self.streams.append(stream)
        return stream


class FakePnp:
    def enumerate(self) -> tuple[_PnpEndpoint, ...]:
        return (
            _PnpEndpoint(
                "USB Measurement Mic",
                "SWD\\MMDEVAPI\\{USB-MIC-ENDPOINT}",
                    r"USB\VID_1234&PID_5678\MIC-SERIAL",
                usb_serial_number="SERIAL",
            ),
            _PnpEndpoint(
                "Built-in Microphone",
                "SWD\\MMDEVAPI\\{BUILTIN-ENDPOINT}",
                None,
            ),
        )


def test_windows_backend_requires_windows_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    with pytest.raises(AudioBackendError, match="only run on Windows"):
        WindowsAudioBackend(audio_api=FakeAudioApi(), pnp_enumerator=FakePnp())


def test_microphone_diagnostics_explain_unmatched_wasapi_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")

    class MismatchedPnp:
        def enumerate(self):
            return (
                _PnpEndpoint(
                    "Eversolo EM-01",
                    r"SWD\MMDEVAPI\{EM01}",
                    r"USB\VID_1234&PID_5678\MIC-SERIAL",
                ),
            )

    backend = WindowsAudioBackend(
        audio_api=FakeAudioApi(),
        pnp_enumerator=MismatchedPnp(),
    )
    report = backend.diagnose_microphone_discovery()

    assert "PortAudio input endpoints: 2" in report
    assert "USB PnP endpoints: 1" in report
    assert "PortAudio[0]: USB Measurement Mic" in report
    assert "USB PnP identity matches: 0" in report
    assert "no unique PortAudio-to-PnP identity match" in report
    assert "SERIAL" not in report


def test_raw_portaudio_input_candidates_are_listed_without_pnp_filtering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    # No PnP identity is available: raw discovery must still expose the input.
    class EmptyPnp:
        def enumerate(self):
            return ()

    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=EmptyPnp())
    candidates = backend.list_input_candidates()

    assert len(candidates) == 2
    assert candidates[0].device_id == "portaudio:0"
    assert candidates[0].name == "USB Measurement Mic"
    assert candidates[0].input_channels == 2
    assert candidates[0].default_sample_rate_hz == 48_000
    assert candidates[0].host_api == "Windows WASAPI"
    # Raw visibility must not silently promote a candidate to a verified mic.
    assert backend.list_microphones() == ()


def test_backend_lists_only_uniquely_verified_usb_microphones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())
    microphones = backend.list_microphones()
    assert len(microphones) == 1
    assert microphones[0].vendor_id == 0x1234
    assert microphones[0].product_id == 0x5678
    assert microphones[0].serial_number == "SERIAL"
    assert microphones[0].sample_rates_hz == (44_100, 48_000, 88_200, 96_000, 176_400, 192_000)
    assert microphones[0].default_sample_rate_hz == 48_000


def test_backend_matches_generic_usb_audio_device_endpoint_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices[0]["name"] = "Microphone (USB Audio Device)"

    class GenericUsbPnp:
        def enumerate(self):
            return (
                _PnpEndpoint(
                    "USB Audio Device",
                    r"SWD\MMDEVAPI\{GENERIC-USB-MIC}",
                    r"USB\VID_1234&PID_5678\MIC-SERIAL",
                    "Generic",
                    "USB Audio Device",
                    "MIC-SERIAL",
                ),
            )

    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=GenericUsbPnp())

    microphones = backend.list_microphones()

    assert len(microphones) == 1
    assert microphones[0].vendor_id == 0x1234
    assert microphones[0].product_id == 0x5678
    assert microphones[0].serial_number == "MIC-SERIAL"


def test_backend_matches_wasapi_and_pnp_names_with_windows_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices[0]["name"] = "Microphone (Eversolo EM-01)"
    pnp = type(
        "EversoloPnp",
        (),
        {
            "enumerate": lambda self: (
                _PnpEndpoint(
                    "Eversolo EM-01",
                    r"SWD\MMDEVAPI\{EM01}",
                    r"USB\VID_1234&PID_5678\MIC-SERIAL",
                    "Eversolo",
                    "EM-01",
                    "EM01SERIAL",
                ),
            )
        },
    )()
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=pnp)
    microphones = backend.list_microphones()
    assert len(microphones) == 1
    assert microphones[0].product == "EM-01"


def test_backend_matches_generic_pnp_name_using_usb_product_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices[0]["name"] = "Microphone (Eversolo EM-01)"

    class GenericPnp:
        def enumerate(self):
            return (
                _PnpEndpoint(
                    "USB Audio Device",
                    r"SWD\MMDEVAPI\{EM01}",
                    r"USB\VID_1234&PID_5678\MIC-SERIAL",
                    "Eversolo",
                    "EM-01",
                    "EM01SERIAL",
                ),
            )

    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=GenericPnp())
    microphones = backend.list_microphones()

    assert len(microphones) == 1
    assert microphones[0].manufacturer == "Eversolo"
    assert microphones[0].product == "EM-01"
    assert microphones[0].sample_rates_hz == (48_000,)


def test_backend_omits_ambiguous_pnp_name_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")

    class AmbiguousPnp(FakePnp):
        def enumerate(self) -> tuple[_PnpEndpoint, ...]:
            first = super().enumerate()[0]
            return (first, first)

    backend = WindowsAudioBackend(audio_api=FakeAudioApi(), pnp_enumerator=AmbiguousPnp())
    assert backend.list_microphones() == ()


def test_backend_lists_playback_separately(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    backend = WindowsAudioBackend(audio_api=FakeAudioApi(), pnp_enumerator=FakePnp())
    outputs = backend.list_outputs()
    assert len(outputs) == 1
    assert outputs[0].name == "Laptop Speakers"
    assert outputs[0].output_channels == 2


def test_backend_lists_non_wasapi_headphones_when_wasapi_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices.append({
        "name": "USB Headphones",
        "max_input_channels": 0,
        "max_output_channels": 2,
        "default_samplerate": 48_000,
        "hostapi": 1,
    })
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())

    outputs = backend.list_outputs()

    assert {item.name for item in outputs} == {"Laptop Speakers", "USB Headphones"}
    headphones = next(item for item in outputs if item.name == "USB Headphones")
    assert headphones.host_api == "MME"
    assert headphones.output_channels == 2
    assert headphones.sample_rates_hz


def test_backend_prefers_wasapi_alias_but_keeps_other_output_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices.extend([
        {
            "name": "Laptop Speakers",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48_000,
            "hostapi": 1,
        },
        {
            "name": "Bluetooth Headphones",
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48_000,
            "hostapi": 1,
        },
    ])
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())

    outputs = backend.list_outputs()

    assert [item.name for item in outputs].count("Laptop Speakers") == 1
    speakers = next(item for item in outputs if item.name == "Laptop Speakers")
    assert speakers.host_api == "Windows WASAPI"
    assert any(item.name == "Bluetooth Headphones" for item in outputs)


def test_capture_stream_selects_requested_channel_and_reports_overflow() -> None:
    raw = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32).tobytes()
    stream = _CaptureStream(FakeStream(raw=raw, overflow=True), 2, 1)
    frames, status = stream.read(2)
    np.testing.assert_allclose(frames, [0.2, 0.4])
    assert status == 1


def test_playback_stream_queues_interleaved_float32_before_explicit_start() -> None:
    raw = FakeStream()
    playback_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=128)
    timing_queue = queue.Queue()
    counters = {
        "dropped_input_blocks": 0,
        "dropped_input_frames": 0,
        "underrun_blocks": 0,
        "underrun_frames": 0,
        "dropped_timing_blocks": 0,
    }
    stream = _PlaybackStream(raw, 2, playback_queue, timing_queue, counters)
    assert not raw.started
    status = stream.write(np.array([[0.1, -0.1], [0.2, -0.2]], dtype=np.float32))
    assert status == 0
    assert not raw.started
    stream.start()
    assert raw.started
    queued = playback_queue.get_nowait()
    np.testing.assert_allclose(queued, [[0.1, -0.1], [0.2, -0.2]])


def _make_playback_stream(channels: int) -> _PlaybackStream:
    return _PlaybackStream(
        FakeStream(),
        channels,
        queue.Queue(maxsize=128),
        queue.Queue(maxsize=128),
        {
            "dropped_input_blocks": 0,
            "dropped_input_frames": 0,
            "underrun_blocks": 0,
            "underrun_frames": 0,
            "dropped_timing_blocks": 0,
        },
    )


def test_playback_stream_rejects_wrong_channel_shape() -> None:
    stream = _make_playback_stream(2)
    with pytest.raises(ValueError, match="configured_channels"):
        stream.write(np.ones((10, 1), dtype=np.float32))


def test_playback_stream_rejects_non_finite_samples() -> None:
    stream = _make_playback_stream(1)
    with pytest.raises(ValueError, match="finite"):
        stream.write(np.array([[np.nan]], dtype=np.float32))


def test_backend_opens_streams_and_closes_on_start_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())
    mic = backend.list_microphones()[0]
    capture = backend.open_capture(
        mic.device_id, sample_rate_hz=48_000, channel=1, block_size_frames=256
    )
    frames, status = capture.read(2)
    np.testing.assert_allclose(frames, [0.2, 0.4])
    assert status == 1
    capture.close()
    assert audio.streams[0].closed

    output = backend.list_outputs()[0]
    playback = backend.open_playback(
        output.device_id, sample_rate_hz=48_000, channels=2, block_size_frames=256
    )
    assert playback.write(np.array([[0.1, -0.1], [0.2, -0.2]], dtype=np.float32)) == 0
    assert not audio.streams[1].started
    playback.start()
    timing = playback.read_timing_block(timeout_seconds=0.1)
    assert timing.first_frame_index == 0
    assert timing.frame_count == 2
    assert timing.dac_time_ns == 1_020_000_000
    assert timing.stream_current_time_ns == 1_010_000_000
    assert timing.callback_monotonic_ns > 0
    assert not timing.underflowed
    second_timing = playback.read_timing_block(timeout_seconds=0.1)
    assert second_timing.first_frame_index == 2
    assert second_timing.underflowed
    assert len(audio.streams[1].callback_outputs) == 2
    np.testing.assert_allclose(
        np.frombuffer(audio.streams[1].callback_outputs[0], dtype=np.float32),
        [0.1, -0.1, 0.2, -0.2],
    )
    np.testing.assert_allclose(
        np.frombuffer(audio.streams[1].callback_outputs[1], dtype=np.float32),
        [0.0, 0.0, 0.0, 0.0],
    )
    assert playback.diagnostics.underrun_blocks == 1
    assert playback.diagnostics.underrun_frames == 2
    playback.close()
    assert audio.streams[1].closed



def test_backend_uses_unique_mme_usb_input_when_wasapi_input_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    # Simulate the layout accepted by the original working discovery path:
    # the microphone is exposed by MME, while WASAPI has no matching input.
    audio.devices[0]["hostapi"] = 1
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())

    microphones = backend.list_microphones()

    assert len(microphones) == 1
    assert microphones[0].name == "USB Measurement Mic"
    assert microphones[0].vendor_id == 0x1234
    assert microphones[0].sample_rates_hz


def test_em01_mme_fallback_remains_diagnostic_but_is_not_measurement_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices[0]["name"] = "Eversolo EM-01"
    audio.devices[0]["hostapi"] = 1
    pnp = type(
        "EversoloPnp",
        (),
        {
            "enumerate": lambda self: (
                _PnpEndpoint(
                    "Eversolo EM-01",
                    r"SWD\MMDEVAPI\{EM01}",
                    r"USB\VID_1234&PID_5678\MIC-SERIAL",
                    "Eversolo",
                    "EM-01",
                    "EM01SERIAL",
                ),
            )
        },
    )()
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=pnp)

    # MME can expose the endpoint for diagnostics, but it cannot satisfy
    # the EM-01 profile's required WASAPI-exclusive capture mode.
    assert backend.list_microphones() == ()
    candidates = backend.list_input_candidates()
    assert any(candidate.name == "Eversolo EM-01" for candidate in candidates)
    with pytest.raises(AudioBackendError, match="no longer present"):
        backend.open_capture(
            r"SWD\MMDEVAPI\{EM01}",
            sample_rate_hz=48_000,
            channel=0,
            block_size_frames=256,
        )


def test_backend_ignores_non_wasapi_duplicate_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices.append({
        "name": "USB Measurement Mic",
        "max_input_channels": 2,
        "max_output_channels": 0,
        "default_samplerate": 48_000,
        "hostapi": 1,
    })
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())
    microphones = backend.list_microphones()
    assert len(microphones) == 1



def test_pnp_enumerator_uses_system_powershell_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setenv("SystemRoot", "C:\\Windows")
    calls: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> SimpleNamespace:
        calls.append(command)
        return SimpleNamespace(stdout="[]")

    monkeypatch.setattr(
        "awavesq.infrastructure.windows_audio.subprocess.run", fake_run
    )
    _WindowsPnpEnumerator().enumerate()

    assert calls
    assert calls[0][0].replace("\\", "/").endswith(
        "System32/WindowsPowerShell/v1.0/powershell.exe"
    )


def test_pnp_enumerator_maps_endpoint_to_usb_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    payload = [{
        "FriendlyName": "USB Measurement Mic",
        "InstanceId": "SWD\\MMDEVAPI\\{ENDPOINT}",
        "ParentChain": [
            "USB\\VID_1234&PID_5678\\MIC-SERIAL",
            "USB\\ROOT_HUB30\\1",
        ],
        "UsbManufacturer": "Eversolo",
        "UsbProduct": "EM-01",
        "UsbSerialNumber": "SERIAL-123",
    }]
    monkeypatch.setattr(
        "awavesq.infrastructure.windows_audio.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stdout=__import__("json").dumps(payload)),
    )
    endpoints = _WindowsPnpEnumerator().enumerate()
    assert len(endpoints) == 1
    assert endpoints[0].endpoint_instance_id == "SWD\\MMDEVAPI\\{ENDPOINT}"
    assert endpoints[0].usb_transport_id == "USB\\VID_1234&PID_5678\\MIC-SERIAL"
    assert endpoints[0].usb_manufacturer == "Eversolo"
    assert endpoints[0].usb_product == "EM-01"
    assert endpoints[0].usb_serial_number == "SERIAL-123"


def test_pnp_enumerator_leaves_non_usb_parent_unverified(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    payload = {
        "FriendlyName": "Built-in Microphone",
        "InstanceId": "SWD\\MMDEVAPI\\{ENDPOINT}",
        "ParentChain": ["HDAUDIO\\FUNC_01&VEN_10EC&DEV_0256"],
    }
    monkeypatch.setattr(
        "awavesq.infrastructure.windows_audio.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stdout=__import__("json").dumps(payload)),
    )
    endpoints = _WindowsPnpEnumerator().enumerate()
    assert len(endpoints) == 1
    assert endpoints[0].usb_transport_id is None


def test_capture_stream_rejects_short_read() -> None:
    stream = _CaptureStream(
        FakeStream(raw=np.array([[0.1, 0.2]], dtype=np.float32).tobytes()),
        2,
        0,
    )
    with pytest.raises(AudioBackendError, match="returned 1 frames"):
        stream.read(2)


def test_backend_probes_real_supported_sample_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.reject_rates.add(96_000)
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())
    rates = backend.list_microphones()[0].sample_rates_hz
    assert 96_000 not in rates
    assert 48_000 in rates



def test_backend_omits_duplicate_wasapi_input_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    duplicate = dict(audio.devices[0])
    audio.devices.append(duplicate)
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())
    assert backend.list_microphones() == ()



@pytest.mark.skipif(platform.system() != "Windows", reason="Windows PowerShell parser is required")
def test_windows_pnp_powershell_script_syntax() -> None:
    from awavesq.infrastructure.windows_audio import _WindowsPnpEnumerator

    encoded = base64.b64encode(_WindowsPnpEnumerator._SCRIPT.encode("utf-16le")).decode("ascii")
    command = (
        "$source = [Text.Encoding]::Unicode.GetString("
        f"[Convert]::FromBase64String('{encoded}')); "
        "$tokens = $null; $errors = $null; "
        "[System.Management.Automation.Language.Parser]::ParseInput("
        "$source, [ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors.Count -gt 0) { $errors | Format-List; exit 1 }"
    )
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )



def test_backend_detects_eversolo_em01_and_locks_native_mono_48khz(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices[0]["name"] = "Eversolo EM-01"
    pnp = type(
        "EversoloPnp",
        (),
        {
            "enumerate": lambda self: (
                _PnpEndpoint(
                    "Eversolo EM-01",
                    r"SWD\MMDEVAPI\{EM01}",
                    r"USB\VID_1234&PID_5678\MIC-SERIAL",
                    "Eversolo",
                    "EM-01",
                    "EM01SERIAL",
                ),
            )
        },
    )()
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=pnp)
    microphone = backend.list_microphones()[0]

    assert microphone.manufacturer == "Eversolo"
    assert microphone.product == "EM-01"
    assert microphone.serial_number == "EM01SERIAL"
    assert microphone.input_channels == 1
    assert microphone.sample_rates_hz == (48_000,)
    assert microphone.default_sample_rate_hz == 48_000
    assert microphone.exclusive_mode_supported is True


def test_em01_uses_exclusive_rates_when_shared_mode_does_not_support_native_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices[0]["name"] = "Eversolo EM-01"
    audio.reject_shared = True
    pnp = type(
        "EversoloPnp",
        (),
        {
            "enumerate": lambda self: (
                _PnpEndpoint(
                    "Eversolo EM-01",
                    r"SWD\MMDEVAPI\{EM01}",
                    r"USB\VID_1234&PID_5678\MIC-SERIAL",
                    "Eversolo",
                    "EM-01",
                    "EM01SERIAL",
                ),
            )
        },
    )()
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=pnp)

    microphones = backend.list_microphones()

    assert len(microphones) == 1
    assert microphones[0].sample_rates_hz == (48_000,)
    assert microphones[0].exclusive_mode_supported is True


def test_unknown_usb_audio_product_is_not_misidentified_as_em01() -> None:
    from awavesq.application.microphone_profiles import detect_usb_microphone_profile

    unknown = UsbMicrophoneDescriptor(
        device_id="unknown",
        name="USB Audio Device",
        sample_rates_hz=(48_000,),
        input_channels=1,
        usb_transport_id=r"USB\VID_1234&PID_5678\SERIAL",
        manufacturer="Generic",
        product="USB Audio Device",
    )
    assert detect_usb_microphone_profile(unknown) is None



def test_usb_serial_fallback_rejects_windows_location_instance_suffix() -> None:
    assert _extract_usb_serial_number(
        r"USB\VID_1234&PID_5678\MIC-SERIAL", None
    ) == "MIC-SERIAL"
    assert _extract_usb_serial_number(
        r"USB\VID_1234&PID_5678\6&2A1B3C4D&0&0000", None
    ) is None
    assert _extract_usb_serial_number(
        r"USB\VID_1234&PID_5678\6&2A1B3C4D&0&0000", "REAL-SERIAL"
    ) == "REAL-SERIAL"



def test_em01_requires_exclusive_wasapi_mode_for_native_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices[0]["name"] = "Eversolo EM-01"
    audio.reject_exclusive = True
    pnp = type(
        "EversoloPnp",
        (),
        {
            "enumerate": lambda self: (
                _PnpEndpoint(
                    "Eversolo EM-01",
                    r"SWD\MMDEVAPI\{EM01}",
                    r"USB\VID_1234&PID_5678\MIC-SERIAL",
                    "Eversolo",
                    "EM-01",
                    "EM01SERIAL",
                ),
            )
        },
    )()
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=pnp)
    # A WASAPI EM-01 without exclusive support must not be presented as a
    # measurement-ready microphone; the raw endpoint remains diagnosable.
    assert backend.list_microphones() == ()
    candidates = backend.list_input_candidates()
    assert any(candidate.name == "Eversolo EM-01" for candidate in candidates)


def test_capture_format_probe_failure_invalidates_endpoint_before_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())
    microphone = backend.list_microphones()
    assert microphone
    audio.reject_rates.add(48_000)

    # open_capture re-enumerates the endpoint. If the required format no longer
    # passes discovery validation, it must fail closed before creating a stream.
    with pytest.raises(
        AudioBackendError,
        match="Requested sample rate is not supported by this USB microphone.",
    ):
        backend.open_capture(
            microphone[0].device_id,
            sample_rate_hz=48_000,
            channel=0,
            block_size_frames=256,
        )
    assert audio.streams == []


def test_capture_stream_creation_failure_has_endpoint_and_mode_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())
    microphone = backend.list_microphones()[0]
    audio.input_stream_error = OSError("device is busy")

    with pytest.raises(
        AudioBackendError,
        match=r"Cannot create shared capture stream for USB Measurement Mic at 48000 Hz: OSError: device is busy",
    ):
        backend.open_capture(
            microphone.device_id,
            sample_rate_hz=48_000,
            channel=0,
            block_size_frames=256,
        )


def test_capture_start_failure_closes_stream_and_preserves_original_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())
    microphone = backend.list_microphones()[0]
    audio.input_start_error = OSError("endpoint disappeared")

    with pytest.raises(
        AudioBackendError,
        match=r"Cannot start shared capture stream for USB Measurement Mic at 48000 Hz: OSError: endpoint disappeared",
    ) as error:
        backend.open_capture(
            microphone.device_id,
            sample_rate_hz=48_000,
            channel=0,
            block_size_frames=256,
        )

    assert isinstance(error.value.__cause__, OSError)
    assert audio.streams[-1].closed


def test_backend_capture_callback_preserves_adc_timestamps_and_frame_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    backend = WindowsAudioBackend(audio_api=FakeAudioApi(), pnp_enumerator=FakePnp())
    microphone = backend.list_microphones()[0]
    capture = backend.open_capture(
        microphone.device_id, sample_rate_hz=48_000, channel=1, block_size_frames=256
    )
    block = capture.read_block(timeout_seconds=0.1)
    np.testing.assert_allclose(block.samples, [0.2, 0.4])
    assert block.first_frame_index == 0
    assert block.adc_time_ns == 1_000_000_000
    assert block.stream_current_time_ns == 1_010_000_000
    assert block.callback_monotonic_ns > 0
    assert block.overflowed
    assert not block.samples.flags.writeable
    capture.close()



def test_capture_callback_loss_counters_survive_when_no_later_block_arrives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.callback_repeats = 130
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())
    microphone = backend.list_microphones()[0]
    capture = backend.open_capture(
        microphone.device_id, sample_rate_hz=48_000, channel=0, block_size_frames=256
    )

    diagnostics = capture.diagnostics
    assert diagnostics.dropped_blocks == 2
    assert diagnostics.dropped_frames == 4
    assert diagnostics.malformed_blocks == 0
    # The fake PortAudio driver also reports an input overflow; the cumulative
    # loss counters remain available independently of block consumption.
    assert capture.read_block(timeout_seconds=0.1).overflowed is True
    assert capture.diagnostics.dropped_blocks == 2
    capture.close()



@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.25, 1_250_000_000),
        (0.0, 0),
        (float("nan"), 0),
        (float("inf"), 0),
        (-1.0, 0),
        (None, 0),
        ("invalid", 0),
    ],
)
def test_portaudio_timestamp_conversion_fails_closed(value: object, expected: int) -> None:
    assert _portaudio_timestamp_ns(value) == expected



def test_playback_stream_refuses_to_start_without_prefilled_stimulus() -> None:
    stream = _make_playback_stream(2)
    with pytest.raises(AudioBackendError, match="empty stimulus queue"):
        stream.start()



def test_playback_declared_end_treats_callback_silence_as_intentional(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.output_callback_repeats = 1
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())
    output = backend.list_outputs()[0]
    playback = backend.open_playback(
        output.device_id, sample_rate_hz=48_000, channels=2, block_size_frames=2
    )
    assert playback.write(np.array([[0.1, -0.1], [0.2, -0.2]], dtype=np.float32)) == 0
    playback.start()
    playback.finish()

    raw = audio.streams[-1]
    callback_buffer = bytearray(np.zeros((2, 2), dtype=np.float32).tobytes())
    raw.callback(
        callback_buffer,
        2,
        SimpleNamespace(outputBufferDacTime=1.04, currentTime=1.03),
        SimpleNamespace(output_underflow=False),
    )
    timing = playback.read_timing_block(timeout_seconds=0.1)
    assert not timing.underflowed
    assert playback.diagnostics.underrun_blocks == 0
    assert playback.diagnostics.underrun_frames == 0
    np.testing.assert_allclose(np.frombuffer(callback_buffer, dtype=np.float32), 0.0)
    playback.close()


def test_backend_matches_numbered_windows_microphone_endpoint_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices[0]["name"] = "2- Microphone (Eversolo EM-01)"

    class NumberedPnp:
        def enumerate(self):
            return (
                _PnpEndpoint(
                    "Eversolo EM-01",
                    r"SWD\MMDEVAPI\{EM01}",
                    r"USB\VID_1234&PID_5678\MIC-SERIAL",
                    "Eversolo",
                    "EM-01",
                    "EM01SERIAL",
                ),
            )

    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=NumberedPnp())
    microphones = backend.list_microphones()

    assert len(microphones) == 1
    assert microphones[0].product == "EM-01"



def test_output_enumeration_prefers_wasapi_for_duplicate_endpoint_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices.append({
        "name": "Laptop Speakers",
        "max_input_channels": 0,
        "max_output_channels": 2,
        "default_samplerate": 48_000,
        "hostapi": 1,
    })
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())

    outputs = backend.list_outputs()

    assert len(outputs) == 1
    assert outputs[0].name == "Laptop Speakers"
    assert outputs[0].host_api == "Windows WASAPI"
    assert outputs[0].device_id == "portaudio:1"


def test_output_enumeration_uses_mme_when_wasapi_probe_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices.append({
        "name": "Laptop Speakers",
        "max_input_channels": 0,
        "max_output_channels": 2,
        "default_samplerate": 48_000,
        "hostapi": 1,
    })
    original_check = audio.check_output_settings

    def check_output_settings(**kwargs: Any) -> None:
        if kwargs["device"] == 1:
            raise ValueError("WASAPI endpoint unavailable")
        original_check(**kwargs)

    audio.check_output_settings = check_output_settings  # type: ignore[method-assign]
    opened_devices: list[int] = []
    original_open = audio.RawOutputStream

    def record_output_device(**kwargs: Any) -> FakeStream:
        opened_devices.append(kwargs["device"])
        return original_open(**kwargs)

    audio.RawOutputStream = record_output_device  # type: ignore[method-assign]
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())

    outputs = backend.list_outputs()

    assert len(outputs) == 1
    assert outputs[0].host_api == "MME"
    assert outputs[0].device_id == "portaudio:3"
    playback = backend.open_playback(
        outputs[0].device_id,
        sample_rate_hz=48_000,
        channels=2,
        block_size_frames=256,
    )
    assert opened_devices == [3]
    playback.close()


def test_playback_open_falls_back_when_wasapi_runtime_format_probe_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices.append({
        "name": "Laptop Speakers",
        "max_input_channels": 0,
        "max_output_channels": 2,
        "default_samplerate": 48_000,
        "hostapi": 1,
    })
    fail_wasapi_probe = False
    checked_devices: list[int] = []
    opened_devices: list[int] = []
    original_check = audio.check_output_settings
    original_open = audio.RawOutputStream

    def check_output_settings(**kwargs: Any) -> None:
        device = kwargs["device"]
        checked_devices.append(device)
        if fail_wasapi_probe and device == 1:
            raise OSError("WASAPI endpoint lost access after discovery")
        original_check(**kwargs)

    def open_output(**kwargs: Any) -> FakeStream:
        opened_devices.append(kwargs["device"])
        return original_open(**kwargs)

    audio.check_output_settings = check_output_settings  # type: ignore[method-assign]
    audio.RawOutputStream = open_output  # type: ignore[method-assign]
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())

    outputs = backend.list_outputs()
    assert len(outputs) == 1
    assert outputs[0].host_api == "Windows WASAPI"
    fail_wasapi_probe = True
    checked_devices.clear()

    playback = backend.open_playback(
        outputs[0].device_id,
        sample_rate_hz=48_000,
        channels=2,
        block_size_frames=256,
    )

    assert checked_devices == [1, 3]
    assert opened_devices == [3]
    playback.close()


def test_playback_open_falls_back_to_mme_when_wasapi_stream_creation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices.append({
        "name": "Laptop Speakers",
        "max_input_channels": 0,
        "max_output_channels": 2,
        "default_samplerate": 48_000,
        "hostapi": 1,
    })
    opened_devices: list[int] = []
    original_open = audio.RawOutputStream

    def open_output(**kwargs: Any) -> FakeStream:
        device = kwargs["device"]
        opened_devices.append(device)
        if device == 1:
            raise OSError("WASAPI endpoint became unavailable")
        return original_open(**kwargs)

    audio.RawOutputStream = open_output  # type: ignore[method-assign]
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())

    outputs = backend.list_outputs()
    assert len(outputs) == 1
    assert outputs[0].host_api == "Windows WASAPI"

    playback = backend.open_playback(
        outputs[0].device_id,
        sample_rate_hz=48_000,
        channels=2,
        block_size_frames=256,
    )

    assert opened_devices == [1, 3]
    playback.close()


def test_playback_open_resolves_selected_endpoint_after_portaudio_indices_shift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.devices.append({
        "name": "Laptop Speakers",
        "max_input_channels": 0,
        "max_output_channels": 2,
        "default_samplerate": 48_000,
        "hostapi": 1,
    })
    opened_devices: list[int] = []
    original_open = audio.RawOutputStream

    def record_output(**kwargs: Any) -> FakeStream:
        opened_devices.append(kwargs["device"])
        return original_open(**kwargs)

    audio.RawOutputStream = record_output  # type: ignore[method-assign]
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())
    outputs = backend.list_outputs()
    assert outputs[0].device_id == "portaudio:1"
    assert outputs[0].host_api == "Windows WASAPI"

    # A newly attached endpoint shifts the PortAudio indices after discovery.
    audio.devices.insert(1, {
        "name": "USB DAC",
        "max_input_channels": 0,
        "max_output_channels": 2,
        "default_samplerate": 48_000,
        "hostapi": 1,
    })

    playback = backend.open_playback(
        outputs[0].device_id,
        sample_rate_hz=48_000,
        channels=2,
        block_size_frames=256,
    )

    assert opened_devices == [2]
    playback.close()


def test_backend_playback_callback_reports_runtime_underrun(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.output_callback_repeats = 2
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())
    output = backend.list_outputs()[0]
    playback = backend.open_playback(
        output.device_id, sample_rate_hz=48_000, channels=2, block_size_frames=2
    )
    assert playback.write(np.array([[0.1, -0.1], [0.2, -0.2]], dtype=np.float32)) == 0
    playback.start()

    assert playback.diagnostics.underrun_blocks == 1
    assert playback.diagnostics.underrun_frames == 2
    assert not playback.read_timing_block(timeout_seconds=0.1).underflowed
    assert playback.read_timing_block(timeout_seconds=0.1).underflowed
    playback.close()


def test_backend_playback_callback_counts_dropped_timing_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    audio = FakeAudioApi()
    audio.output_callback_repeats = 130
    backend = WindowsAudioBackend(audio_api=audio, pnp_enumerator=FakePnp())
    output = backend.list_outputs()[0]
    playback = backend.open_playback(
        output.device_id, sample_rate_hz=48_000, channels=2, block_size_frames=2
    )
    assert playback.write(np.array([[0.1, -0.1], [0.2, -0.2]], dtype=np.float32)) == 0
    playback.start()

    assert playback.diagnostics.underrun_blocks == 129
    assert playback.diagnostics.dropped_timing_blocks == 2
    playback.close()


def test_playback_start_preserves_primary_error_and_retries_failed_cleanup() -> None:
    class CloseFailingOnceStream(FakeStream):
        def __init__(self) -> None:
            super().__init__()
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            if self.close_calls == 1:
                raise RuntimeError("secondary close failure")
            self.closed = True

    raw = CloseFailingOnceStream()
    raw.start_error = OSError("primary DAC start failure")
    stream = _PlaybackStream(
        raw,
        2,
        queue.Queue(maxsize=128),
        queue.Queue(maxsize=128),
        {
            "dropped_input_blocks": 0,
            "dropped_input_frames": 0,
            "underrun_blocks": 0,
            "underrun_frames": 0,
            "dropped_timing_blocks": 0,
        },
    )
    assert stream.write(np.ones((2, 2), dtype=np.float32)) == 0

    with pytest.raises(OSError, match="primary DAC start failure") as error:
        stream.start()

    assert not raw.closed
    assert any("secondary close failure" in note for note in getattr(error.value, "__notes__", []))
    stream.close()
    assert raw.closed
    assert raw.close_calls == 2


def test_capture_close_preserves_stop_error_and_retries_failed_close() -> None:
    class StopAndCloseFailingOnceStream(FakeStream):
        def __init__(self) -> None:
            super().__init__()
            self.stop_calls = 0
            self.close_calls = 0

        def stop(self) -> None:
            self.stop_calls += 1
            if self.stop_calls == 1:
                raise OSError("primary ADC stop failure")

        def close(self) -> None:
            self.close_calls += 1
            if self.close_calls == 1:
                raise RuntimeError("secondary ADC close failure")
            self.closed = True

    raw = StopAndCloseFailingOnceStream()
    stream = _CaptureStream(raw, channel_count=1, selected_channel=0)

    with pytest.raises(OSError, match="primary ADC stop failure") as error:
        stream.close()

    assert not raw.closed
    assert any("secondary ADC close failure" in note for note in getattr(error.value, "__notes__", []))
    stream.close()
    assert raw.closed
    assert raw.stop_calls == 2
    assert raw.close_calls == 2


def test_playback_close_preserves_stop_error_and_retries_failed_close() -> None:
    class StopAndCloseFailingOnceStream(FakeStream):
        def __init__(self) -> None:
            super().__init__()
            self.stop_calls = 0
            self.close_calls = 0

        def stop(self) -> None:
            self.stop_calls += 1
            if self.stop_calls == 1:
                raise OSError("primary DAC stop failure")

        def close(self) -> None:
            self.close_calls += 1
            if self.close_calls == 1:
                raise RuntimeError("secondary DAC close failure")
            self.closed = True

    raw = StopAndCloseFailingOnceStream()
    stream = _PlaybackStream(
        raw,
        2,
        queue.Queue(maxsize=128),
        queue.Queue(maxsize=128),
        {
            "dropped_input_blocks": 0,
            "dropped_input_frames": 0,
            "underrun_blocks": 0,
            "underrun_frames": 0,
            "dropped_timing_blocks": 0,
        },
    )
    assert stream.write(np.ones((2, 2), dtype=np.float32)) == 0
    stream.start()

    with pytest.raises(OSError, match="primary DAC stop failure") as error:
        stream.close()

    assert not raw.closed
    assert any("secondary DAC close failure" in note for note in getattr(error.value, "__notes__", []))
    stream.close()
    assert raw.closed
    assert raw.stop_calls == 2
    assert raw.close_calls == 2
