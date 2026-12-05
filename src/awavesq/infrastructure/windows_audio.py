"""Windows audio backend for USB measurement microphones and separate DSP playback.

The backend intentionally fails closed: a PortAudio input is exposed as a
measurement microphone only when its Windows PnP endpoint can be uniquely
matched to an ancestor USB VID/PID device.
"""
from __future__ import annotations

import json
import os
import platform
import queue
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from awavesq.application.ports.audio import (
    AudioCaptureBlock,
    AudioPlaybackTimingBlock,
    AudioInputCandidate,
    AudioOutputDescriptor,
    UsbMicrophoneDescriptor,
)
from awavesq.application.microphone_profiles import detect_usb_microphone_profile

_PROBE_RATES = (44_100, 48_000, 88_200, 96_000, 176_400, 192_000)
_USB_ID = re.compile(r"USB\\VID_([0-9A-F]{4})&PID_([0-9A-F]{4})", re.IGNORECASE)


class AudioBackendError(RuntimeError):
    """Raised when the Windows audio backend cannot safely open a device."""


@dataclass(frozen=True, slots=True)
class _PnpEndpoint:
    friendly_name: str
    endpoint_instance_id: str
    usb_transport_id: str | None
    usb_manufacturer: str | None = None
    usb_product: str | None = None
    usb_serial_number: str | None = None


class _WindowsPnpEnumerator:
    """Resolve Windows AudioEndpoint devices to their physical PnP parents."""

    _SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$items = @(
  Get-PnpDevice -Class AudioEndpoint -PresentOnly | ForEach-Object {
    $endpoint = $_
    $parent = (Get-PnpDeviceProperty -InstanceId $endpoint.InstanceId -KeyName 'DEVPKEY_Device_Parent' -ErrorAction SilentlyContinue).Data
    $chain = @()
    $cursor = $parent
    $usbManufacturer = $null
    $usbProduct = $null
    $usbSerialNumber = $null
    for ($i = 0; $i -lt 12 -and $cursor; $i++) {
      $chain += [string]$cursor
      if (-not $usbProduct -and $cursor -match '^USB\\VID_[0-9A-F]{4}&PID_[0-9A-F]{4}') {
        $usbDevice = Get-PnpDevice -InstanceId $cursor -ErrorAction SilentlyContinue
        $usbManufacturer = [string]$usbDevice.FriendlyName
        $manufacturerProperty = (Get-PnpDeviceProperty -InstanceId $cursor -KeyName 'DEVPKEY_Device_Manufacturer' -ErrorAction SilentlyContinue).Data
        $productProperty = (Get-PnpDeviceProperty -InstanceId $cursor -KeyName 'DEVPKEY_Device_BusReportedDeviceDesc' -ErrorAction SilentlyContinue).Data
        $serialProperty = (Get-PnpDeviceProperty -InstanceId $cursor -KeyName 'DEVPKEY_Device_SerialNumber' -ErrorAction SilentlyContinue).Data
        if ($serialProperty) { $usbSerialNumber = [string]$serialProperty }
        if ($manufacturerProperty) { $usbManufacturer = [string]$manufacturerProperty }
        if ($productProperty) { $usbProduct = [string]$productProperty }
        if (-not $usbProduct) { $usbProduct = [string]$usbDevice.FriendlyName }
      }
      $cursor = (Get-PnpDeviceProperty -InstanceId $cursor -KeyName 'DEVPKEY_Device_Parent' -ErrorAction SilentlyContinue).Data
    }
    [PSCustomObject]@{
      FriendlyName = [string]$endpoint.FriendlyName
      InstanceId = [string]$endpoint.InstanceId
      ParentChain = @($chain)
      UsbManufacturer = [string]$usbManufacturer
      UsbProduct = [string]$usbProduct
      UsbSerialNumber = [string]$usbSerialNumber
    }
  }
)
ConvertTo-Json -InputObject $items -Depth 4 -Compress
"""

    def enumerate(self) -> tuple[_PnpEndpoint, ...]:
        if platform.system() != "Windows":
            raise AudioBackendError("Windows PnP enumeration is available only on Windows.")
        try:
            system_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
            powershell = (
                os.path.join(
                    system_root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"
                )
                if system_root
                else "powershell.exe"
            )
            completed = subprocess.run(
                [
                    powershell,
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-Command",
                    self._SCRIPT,
                ],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            payload = json.loads(completed.stdout or "[]")
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            raise AudioBackendError(f"Unable to enumerate Windows audio PnP devices: {exc}") from exc

        if isinstance(payload, dict):
            payload = [payload]
        endpoints: list[_PnpEndpoint] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            friendly = str(item.get("FriendlyName") or "").strip()
            instance = str(item.get("InstanceId") or "").strip()
            parents = item.get("ParentChain") or []
            if isinstance(parents, str):
                parents = [parents]
            chain = [str(value) for value in parents]
            usb_id = next(
                (value for value in chain if _USB_ID.search(value)),
                instance if _USB_ID.search(instance) else None,
            )
            if friendly and instance:
                endpoints.append(
                    _PnpEndpoint(
                        friendly,
                        instance,
                        usb_id,
                        str(item.get("UsbManufacturer") or "").strip() or None,
                        str(item.get("UsbProduct") or "").strip() or None,
                        str(item.get("UsbSerialNumber") or "").strip() or None,
                    )
                )
        return tuple(endpoints)


def _extract_usb_serial_number(transport_id: str, explicit_serial: str | None) -> str | None:
    """Prefer the PnP serial property; accept only serial-shaped instance suffixes.

    Windows synthesizes location-based instance suffixes containing '&' when
    a USB device has no serial. Those must never be treated as hardware serials.
    """
    if explicit_serial and explicit_serial.strip():
        return explicit_serial.strip()
    suffix = transport_id.rsplit("\\", 1)[-1].strip()
    if len(suffix) >= 3 and not any(character in suffix for character in "& #"):
        return suffix
    return None


def _normalise_name(value: str) -> str:
    return " ".join(value.casefold().split())


def _audio_endpoint_names_match(portaudio_name: str, pnp_name: str) -> bool:
    """Match Windows endpoint labels after removing generic wrappers and ordinals.

    PortAudio and the Windows PnP tree can expose the same endpoint with
    different presentation strings, for example "2- Microphone (Eversolo
    EM-01)" versus "Eversolo EM-01". Remove only known generic label tokens;
    retain model/manufacturer tokens and require a sufficiently specific
    remaining identity before accepting a partial match.
    """
    # Strip only endpoint-role wrappers. Keep transport/product words such
    # as "USB Audio Device": for inexpensive USB microphones these may be
    # the only stable label shared by PortAudio and the Windows PnP endpoint.
    generic_tokens = {
        "microphone", "mic", "input", "endpoint", "capture", "recording",
    }

    def compact(value: str) -> str:
        tokens = re.findall(r"[a-z0-9]+", value.casefold())
        # Windows/PortAudio may prefix duplicate endpoints with an ordinal.
        while tokens and tokens[0].isdigit():
            tokens.pop(0)
        tokens = [token for token in tokens if token not in generic_tokens]
        return "".join(tokens)

    left = compact(portaudio_name)
    right = compact(pnp_name)
    if not left or not right:
        return False
    if left == right:
        return True
    # Avoid matching short model fragments such as "01" or generic "realtek".
    shorter, longer = sorted((left, right), key=len)
    return len(shorter) >= 8 and shorter in longer


def _pnp_endpoint_matches_audio_name(
    portaudio_name: str, endpoint: _PnpEndpoint
) -> bool:
    """Match against endpoint, manufacturer and bus-reported product identities.

    Some Windows drivers expose a generic AudioEndpoint friendly name while
    the physical USB device's manufacturer/product properties contain the
    actual microphone model. Use all available identity fields, but keep the
    caller's uniqueness check so no endpoint is guessed when ambiguous.
    """
    identities = (
        endpoint.friendly_name,
        endpoint.usb_manufacturer or "",
        endpoint.usb_product or "",
        " ".join(
            value for value in (endpoint.usb_manufacturer, endpoint.usb_product)
            if value
        ),
    )
    if any(_audio_endpoint_names_match(portaudio_name, identity) for identity in identities):
        return True

    audio = re.sub(r"[^a-z0-9]", "", portaudio_name.casefold())
    manufacturer = re.sub(
        r"[^a-z0-9]", "", (endpoint.usb_manufacturer or "").casefold()
    )
    product = re.sub(r"[^a-z0-9]", "", (endpoint.usb_product or "").casefold())
    # A short model token is accepted only when paired with its manufacturer.
    return bool(
        manufacturer and product and len(product) >= 3
        and manufacturer in audio and product in audio
    )


def _portaudio_timestamp_ns(value: Any) -> int:
    """Convert a PortAudio stream timestamp; missing/invalid values stay explicitly zero."""
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    if not np.isfinite(seconds) or seconds < 0.0:
        return 0
    return int(round(seconds * 1e9))


@dataclass(frozen=True, slots=True)
class CaptureStreamDiagnostics:
    """Cumulative callback losses; remains readable even if no later block arrives."""

    dropped_blocks: int = 0
    dropped_frames: int = 0
    malformed_blocks: int = 0


class _CaptureStream:
    def __init__(
        self, stream: Any, channel_count: int, selected_channel: int,
        callback_blocks: queue.Queue[AudioCaptureBlock] | None = None,
        callback_counters: dict[str, int] | None = None,
    ) -> None:
        self._stream = stream
        self._channel_count = channel_count
        self._selected_channel = selected_channel
        self._callback_blocks = callback_blocks
        self._callback_counters = callback_counters if callback_counters is not None else {}
        self._closed = False

    @property
    def diagnostics(self) -> CaptureStreamDiagnostics:
        """Return cumulative callback loss counters, including an unreported tail loss."""
        return CaptureStreamDiagnostics(
            dropped_blocks=self._callback_counters.get("dropped_blocks", 0),
            dropped_frames=self._callback_counters.get("dropped_frames", 0),
            malformed_blocks=self._callback_counters.get("malformed_blocks", 0),
        )

    def read_block(self, timeout_seconds: float = 5.0) -> AudioCaptureBlock:
        if self._closed:
            raise AudioBackendError("USB microphone capture stream is closed.")
        if self._callback_blocks is None:
            raise AudioBackendError("Timestamped callback capture is not enabled for this stream.")
        if not np.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Capture block timeout must be positive and finite.")
        try:
            return self._callback_blocks.get(timeout=float(timeout_seconds))
        except queue.Empty as exc:
            raise AudioBackendError("Timed out waiting for a USB microphone callback block.") from exc

    def read(self, frame_count: int) -> tuple[np.ndarray, int]:
        if self._closed:
            raise AudioBackendError("USB microphone capture stream is closed.")
        if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 1:
            raise ValueError("Frame count must be a positive integer.")
        if self._callback_blocks is not None:
            block = self.read_block()
            if block.samples.size != frame_count:
                raise AudioBackendError(
                    f"USB microphone callback returned {block.samples.size} frames; {frame_count} were requested. "
                    "Use read_block() to consume timestamped callback-sized blocks."
                )
            return np.array(block.samples, copy=True), 1 if block.overflowed else 0
        raw, overflowed = self._stream.read(frame_count)
        frames = np.frombuffer(raw, dtype=np.float32)
        if frames.size % self._channel_count:
            raise AudioBackendError("USB microphone returned an incomplete interleaved frame.")
        frames = frames.reshape(-1, self._channel_count)[:, self._selected_channel].copy()
        if frames.size != frame_count:
            raise AudioBackendError(
                f"USB microphone returned {frames.size} frames; {frame_count} were requested."
            )
        return frames, 1 if overflowed else 0

    def close(self) -> None:
        if self._closed:
            return
        stop_error: Exception | None = None
        try:
            self._stream.stop()
        except Exception as exc:
            stop_error = exc
        try:
            self._stream.close()
        except Exception as close_error:
            if stop_error is not None and hasattr(stop_error, "add_note"):
                stop_error.add_note(
                    f"Capture stream close also failed: "
                    f"{type(close_error).__name__}: {close_error}"
                )
            else:
                raise
        else:
            self._closed = True
        if stop_error is not None:
            raise stop_error


@dataclass(frozen=True, slots=True)
class PlaybackStreamDiagnostics:
    """Cumulative output queue, callback underrun and timing-observation losses."""

    dropped_input_blocks: int = 0
    dropped_input_frames: int = 0
    underrun_blocks: int = 0
    underrun_frames: int = 0
    dropped_timing_blocks: int = 0


class _PlaybackStream:
    def __init__(
        self,
        stream: Any,
        channels: int,
        playback_queue: queue.Queue[np.ndarray],
        timing_blocks: queue.Queue[AudioPlaybackTimingBlock],
        counters: dict[str, int],
        playback_state: dict[str, bool] | None = None,
    ) -> None:
        self._stream = stream
        self._channels = channels
        self._playback_queue = playback_queue
        self._timing_blocks = timing_blocks
        self._counters = counters
        self._playback_state = playback_state if playback_state is not None else {"finished": False}
        self._started = False
        self._closed = False

    @property
    def diagnostics(self) -> PlaybackStreamDiagnostics:
        return PlaybackStreamDiagnostics(
            dropped_input_blocks=self._counters.get("dropped_input_blocks", 0),
            dropped_input_frames=self._counters.get("dropped_input_frames", 0),
            underrun_blocks=self._counters.get("underrun_blocks", 0),
            underrun_frames=self._counters.get("underrun_frames", 0),
            dropped_timing_blocks=self._counters.get("dropped_timing_blocks", 0),
        )

    def write(self, frames: np.ndarray) -> int:
        if self._closed:
            raise AudioBackendError("Audio playback stream is closed.")
        samples = np.asarray(frames, dtype=np.float32)
        if samples.ndim == 1 and self._channels == 1:
            samples = samples.reshape(-1, 1)
        if samples.ndim != 2 or samples.shape[1] != self._channels or samples.shape[0] < 1:
            raise ValueError("Playback frames must have shape (non-empty frames, configured_channels).")
        if not np.isfinite(samples).all():
            raise ValueError("Playback frames must contain only finite samples.")
        owned = np.ascontiguousarray(samples).copy()
        try:
            self._playback_queue.put_nowait(owned)
        except queue.Full:
            self._counters["dropped_input_blocks"] += 1
            self._counters["dropped_input_frames"] += int(owned.shape[0])
            return 1
        return 0

    def start(self) -> None:
        """Start the DAC callback only after the caller has preloaded queued audio."""
        if self._closed:
            raise AudioBackendError("Audio playback stream is closed.")
        if self._started:
            return
        if self._playback_queue.empty():
            raise AudioBackendError(
                "Refusing to start playback with an empty stimulus queue."
            )
        try:
            self._stream.start()
        except Exception as exc:
            try:
                self._stream.close()
            except Exception as cleanup_error:
                if hasattr(exc, "add_note"):
                    exc.add_note(
                        f"Playback stream cleanup also failed: "
                        f"{type(cleanup_error).__name__}: {cleanup_error}"
                    )
            else:
                self._closed = True
            raise
        self._started = True

    def read_timing_block(self, timeout_seconds: float = 5.0) -> AudioPlaybackTimingBlock:
        if self._closed:
            raise AudioBackendError("Audio playback stream is closed.")
        if not np.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Playback timing timeout must be positive and finite.")
        try:
            return self._timing_blocks.get(timeout=float(timeout_seconds))
        except queue.Empty as exc:
            raise AudioBackendError("Timed out waiting for a DAC callback timing block.") from exc

    def finish(self) -> None:
        """Mark queued stimulus complete; callback silence after drain is intentional."""
        if self._closed:
            raise AudioBackendError("Audio playback stream is closed.")
        if not self._started:
            raise AudioBackendError("Cannot finish playback before the stream is started.")
        self._playback_state["finished"] = True

    def close(self) -> None:
        if self._closed:
            return
        stop_error: Exception | None = None
        if self._started:
            try:
                self._stream.stop()
            except Exception as exc:
                stop_error = exc
        try:
            self._stream.close()
        except Exception as close_error:
            if stop_error is not None and hasattr(stop_error, "add_note"):
                stop_error.add_note(
                    f"Playback stream close also failed: "
                    f"{type(close_error).__name__}: {close_error}"
                )
            else:
                raise
        else:
            self._closed = True
        if stop_error is not None:
            raise stop_error


class WindowsAudioBackend:
    """Windows-only sounddevice/PortAudio adapter with strict USB PnP filtering."""

    def __init__(self, audio_api: Any | None = None, pnp_enumerator: Any | None = None) -> None:
        if platform.system() != "Windows":
            raise AudioBackendError("WindowsAudioBackend can only run on Windows.")
        if audio_api is None:
            try:
                import sounddevice as audio_api_module
            except ImportError as exc:
                raise AudioBackendError(
                    "Install AwaveSQ desktop audio dependencies to enable Windows audio."
                ) from exc
            audio_api = audio_api_module
        self._audio = audio_api
        self._pnp = pnp_enumerator or _WindowsPnpEnumerator()
        self._microphone_indices: dict[str, int] = {}
        self._microphone_is_wasapi: dict[str, bool] = {}
        self._output_indices: dict[str, int] = {}
        self._output_descriptors: dict[str, AudioOutputDescriptor] = {}

    def _devices(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        devices = self._audio.query_devices()
        hostapis = self._audio.query_hostapis()
        return list(devices), list(hostapis)

    @staticmethod
    def _is_wasapi_device(device: dict[str, Any], hostapis: list[dict[str, Any]]) -> bool:
        hostapi_index = int(device.get("hostapi", -1))
        if hostapi_index < 0 or hostapi_index >= len(hostapis):
            return False
        return "wasapi" in str(hostapis[hostapi_index].get("name", "")).casefold()

    def _supports_input(
        self, index: int, channels: int, *, extra_settings: Any | None = None
    ) -> tuple[int, ...]:
        supported: list[int] = []
        for rate in _PROBE_RATES:
            try:
                self._audio.check_input_settings(
                    device=index, channels=channels, dtype="float32", samplerate=rate,
                    **({"extra_settings": extra_settings} if extra_settings is not None else {}),
                )
            except Exception:
                continue
            supported.append(rate)
        return tuple(supported)

    def _supports_output(self, index: int, channels: int) -> tuple[int, ...]:
        supported: list[int] = []
        for rate in _PROBE_RATES:
            try:
                self._audio.check_output_settings(
                    device=index, channels=channels, dtype="float32", samplerate=rate
                )
            except Exception:
                continue
            supported.append(rate)
        return tuple(supported)

    def diagnose_microphone_discovery(self) -> str:
        """Return a privacy-safe raw inventory explaining why USB inputs were filtered."""
        try:
            devices, hostapis = self._devices()
        except Exception as exc:
            return f"PortAudio enumeration failed: {type(exc).__name__}: {exc}"
        try:
            endpoints = self._pnp.enumerate()
        except Exception as exc:
            return f"Windows PnP enumeration failed: {type(exc).__name__}: {exc}"

        usb_endpoints = tuple(endpoint for endpoint in endpoints if endpoint.usb_transport_id)
        lines = [
            f"PortAudio input endpoints: {sum(int(item.get('max_input_channels', 0)) > 0 for item in devices)}",
            f"USB PnP endpoints: {len(usb_endpoints)}",
        ]
        for endpoint in endpoints:
            ids = _USB_ID.search(endpoint.usb_transport_id or "")
            transport = f"USB VID:{ids.group(1)} PID:{ids.group(2)}" if ids else "USB parent not verified"
            lines.append(f"PnP: {endpoint.friendly_name} [{transport}]")
        for index, device in enumerate(devices):
            channels = int(device.get("max_input_channels", 0))
            if channels < 1:
                continue
            hostapi_index = int(device.get("hostapi", -1))
            hostapi_name = (
                str(hostapis[hostapi_index].get("name", "unknown"))
                if 0 <= hostapi_index < len(hostapis)
                else "unknown"
            )
            name = str(device.get("name", ""))
            matches = [
                endpoint for endpoint in usb_endpoints
                if _pnp_endpoint_matches_audio_name(name, endpoint)
            ]
            lines.append(
                f"PortAudio[{index}]: {name} | {channels} ch | {hostapi_name} | "
                f"USB PnP identity matches: {len(matches)}"
            )
        if not usb_endpoints:
            lines.append("Reason: Windows PnP did not resolve an AudioEndpoint to a USB VID/PID parent.")
        elif not any("USB PnP identity matches: 1" in line for line in lines):
            lines.append("Reason: no unique PortAudio-to-PnP identity match was found.")
        lines.append("Serial numbers and full PnP instance IDs are intentionally omitted.")
        return "\n".join(lines)

    def list_input_candidates(self) -> tuple[AudioInputCandidate, ...]:
        """List every PortAudio capture endpoint before USB/PnP safety filtering.

        This deliberately mirrors the permissive discovery behavior of the
        original working build. Candidates are informational only; they are
        not measurement-ready until list_microphones() verifies USB identity
        and supported capture formats.
        """
        devices, hostapis = self._devices()
        candidates: list[AudioInputCandidate] = []
        for index, device in enumerate(devices):
            channels = int(device.get("max_input_channels", 0))
            if channels < 1:
                continue
            hostapi_index = int(device.get("hostapi", -1))
            hostapi = (
                str(hostapis[hostapi_index].get("name", "Unknown"))
                if 0 <= hostapi_index < len(hostapis)
                else "Unknown"
            )
            default_rate = int(round(float(device.get("default_samplerate", 0) or 0)))
            candidates.append(AudioInputCandidate(
                device_id=f"portaudio:{index}",
                name=str(device.get("name") or f"Audio input {index}"),
                host_api=hostapi,
                input_channels=channels,
                default_sample_rate_hz=default_rate,
            ))
        return tuple(candidates)

    def list_microphones(self) -> tuple[UsbMicrophoneDescriptor, ...]:
        devices, hostapis = self._devices()
        endpoints = self._pnp.enumerate()
        usb_endpoints = tuple(
            endpoint for endpoint in endpoints if endpoint.usb_transport_id
        )

        result: list[UsbMicrophoneDescriptor] = []
        self._microphone_indices.clear()
        self._microphone_is_wasapi.clear()
        wasapi_input_names = [
            _normalise_name(str(device.get("name", "")))
            for device in devices
            if int(device.get("max_input_channels", 0)) > 0
            and self._is_wasapi_device(device, hostapis)
        ]
        for index, device in enumerate(devices):
            channels = int(device.get("max_input_channels", 0))
            normalised_name = _normalise_name(str(device.get("name", "")))
            is_wasapi = self._is_wasapi_device(device, hostapis)
            if channels < 1:
                continue
            if is_wasapi:
                # Prefer the native WASAPI endpoint, but do not make WASAPI a
                # hard requirement: older working builds exposed PortAudio MME
                # and DirectSound inputs as well.
                if wasapi_input_names.count(normalised_name) != 1:
                    continue
            else:
                # A non-WASAPI alias is a fallback only when no WASAPI endpoint
                # with the same name exists and the fallback name is unique.
                all_input_names = [
                    _normalise_name(str(item.get("name", "")))
                    for item in devices
                    if int(item.get("max_input_channels", 0)) > 0
                ]
                if (
                    wasapi_input_names.count(normalised_name) > 0
                    or all_input_names.count(normalised_name) != 1
                ):
                    continue
            matches = [
                endpoint for endpoint in usb_endpoints
                if _pnp_endpoint_matches_audio_name(
                    str(device.get("name", "")), endpoint
                )
            ]
            # Ambiguous endpoint labels are intentionally excluded rather than guessed.
            if len(matches) != 1:
                continue
            endpoint = matches[0]
            transport = endpoint.usb_transport_id or ""
            ids = _USB_ID.search(transport)
            if ids is None:
                continue
            profile = detect_usb_microphone_profile(
                UsbMicrophoneDescriptor(
                    device_id=endpoint.endpoint_instance_id,
                    name=endpoint.friendly_name,
                    sample_rates_hz=(48_000,),
                    input_channels=1,
                    usb_transport_id=transport,
                    manufacturer=endpoint.usb_manufacturer,
                    product=endpoint.usb_product,
                )
            )
            selected_channels = profile.channels if profile is not None else min(channels, 2)
            if channels < selected_channels:
                continue
            exclusive_supported: bool | None = None
            if profile is not None:
                exclusive_rates: tuple[int, ...] = ()
                if is_wasapi:
                    # Windows shared mode may resample even when PortAudio accepts
                    # 48 kHz. Probe WASAPI exclusive mode before treating it as the
                    # EM-01's native ADC rate.
                    try:
                        exclusive_settings = self._audio.WasapiSettings(exclusive=True)
                        exclusive_rates = self._supports_input(
                            index, selected_channels, extra_settings=exclusive_settings
                        )
                        exclusive_supported = profile.native_sample_rate_hz in exclusive_rates
                    except Exception:
                        exclusive_supported = False
                else:
                    # MME/DirectSound cannot provide the required WASAPI
                    # exclusive capture path for a known native-rate profile.
                    exclusive_supported = False
                if exclusive_supported is not True:
                    # A known native-rate profile is measurement-ready only
                    # after its required WASAPI-exclusive format is verified.
                    # Non-WASAPI aliases remain visible in raw candidates for
                    # diagnosis, but must never be treated as equivalent capture.
                    continue
                shared_rates = self._supports_input(index, selected_channels)
                validated_rates = exclusive_rates if is_wasapi else shared_rates
                rates = (
                    (profile.native_sample_rate_hz,)
                    if profile.native_sample_rate_hz in validated_rates
                    else ()
                )
            else:
                rates = self._supports_input(index, selected_channels)
            if not rates:
                continue
            default_rate = int(float(device.get("default_samplerate", 0)) or 0)
            descriptor = UsbMicrophoneDescriptor(
                device_id=endpoint.endpoint_instance_id,
                name=endpoint.friendly_name,
                sample_rates_hz=rates,
                input_channels=selected_channels,
                usb_transport_id=transport,
                vendor_id=int(ids.group(1), 16),
                product_id=int(ids.group(2), 16),
                serial_number=_extract_usb_serial_number(transport, endpoint.usb_serial_number),
                default_sample_rate_hz=default_rate if default_rate in rates else None,
                exclusive_mode_supported=exclusive_supported,
                manufacturer=endpoint.usb_manufacturer,
                product=endpoint.usb_product,
            )
            result.append(descriptor)
            self._microphone_indices[descriptor.device_id] = index
            self._microphone_is_wasapi[descriptor.device_id] = is_wasapi
        return tuple(result)

    def list_outputs(self) -> tuple[AudioOutputDescriptor, ...]:
        """Enumerate playback endpoints from every PortAudio host API.

        WASAPI is preferred when Windows exposes the same endpoint through
        multiple APIs. MME/DirectSound remain valid fallbacks; they are not
        silently discarded merely because WASAPI is unavailable.
        """
        devices, hostapis = self._devices()
        result: list[AudioOutputDescriptor] = []
        self._output_indices.clear()
        self._output_descriptors.clear()
        ordered = sorted(
            enumerate(devices),
            key=lambda pair: (
                not self._is_wasapi_device(pair[1], hostapis),
                pair[0],
            ),
        )
        selected_names: set[str] = set()
        for index, device in ordered:
            channels = int(device.get("max_output_channels", 0))
            if channels < 1:
                continue
            name = str(device.get("name") or f"Audio output {index}")
            normalised_name = _normalise_name(name)
            if normalised_name in selected_names:
                continue
            probe_channels = min(channels, 2)
            rates = self._supports_output(index, probe_channels)
            if not rates:
                continue
            hostapi_index = int(device.get("hostapi", -1))
            host_api = (
                str(hostapis[hostapi_index].get("name", "Unknown"))
                if 0 <= hostapi_index < len(hostapis)
                else "Unknown"
            )
            descriptor = AudioOutputDescriptor(
                device_id=f"portaudio:{index}",
                name=name,
                sample_rates_hz=rates,
                output_channels=probe_channels,
                host_api=host_api,
            )
            result.append(descriptor)
            self._output_indices[descriptor.device_id] = index
            self._output_descriptors[descriptor.device_id] = descriptor
            selected_names.add(normalised_name)
        return tuple(result)

    def open_capture(
        self,
        device_id: str,
        *,
        sample_rate_hz: int,
        channel: int,
        block_size_frames: int,
    ) -> _CaptureStream:
        microphones = {item.device_id: item for item in self.list_microphones()}
        descriptor = microphones.get(device_id)
        index = self._microphone_indices.get(device_id)
        if descriptor is None or index is None:
            raise AudioBackendError("USB measurement microphone is no longer present.")
        if sample_rate_hz not in descriptor.sample_rates_hz:
            raise AudioBackendError("Requested sample rate is not supported by this USB microphone.")
        if channel < 0 or channel >= descriptor.input_channels:
            raise AudioBackendError("Requested USB microphone channel is unavailable.")
        channel_count = descriptor.input_channels
        profile = detect_usb_microphone_profile(descriptor)
        extra_settings = None
        if profile is not None:
            if (
                not self._microphone_is_wasapi.get(device_id, False)
                or descriptor.exclusive_mode_supported is not True
            ):
                raise AudioBackendError(
                    f"{profile.display_name} requires verified WASAPI exclusive mode at "
                    f"{profile.native_sample_rate_hz} Hz; this capture endpoint cannot provide it."
                )
            extra_settings = self._audio.WasapiSettings(exclusive=True)
        # MME/DirectSound fallback devices do not support WASAPI exclusive
        # settings. Their 48 kHz capability is still probed explicitly, but
        # Windows shared-mixer behavior is not represented as bit-perfect.
        settings_kwargs = {"extra_settings": extra_settings} if extra_settings is not None else {}
        try:
            self._audio.check_input_settings(
                device=index, channels=channel_count, dtype="float32",
                samplerate=sample_rate_hz, **settings_kwargs,
            )
        except Exception as exc:
            mode = "WASAPI exclusive" if extra_settings is not None else "shared"
            raise AudioBackendError(
                f"Cannot validate {mode} capture for {descriptor.name} "
                f"at {sample_rate_hz} Hz: {type(exc).__name__}: {exc}"
            ) from exc
        callback_blocks: queue.Queue[AudioCaptureBlock] = queue.Queue(maxsize=128)
        frame_index = 0
        dropped_callback_block = False
        callback_counters = {"dropped_blocks": 0, "dropped_frames": 0, "malformed_blocks": 0}

        def capture_callback(indata: Any, frames: int, timing: Any, status: Any) -> None:
            nonlocal frame_index, dropped_callback_block
            callback_monotonic_ns = time.perf_counter_ns()
            first_frame = frame_index
            frame_index += int(frames)
            raw = np.frombuffer(indata, dtype=np.float32)
            if raw.size != int(frames) * channel_count:
                callback_counters["malformed_blocks"] += 1
                callback_counters["dropped_frames"] += int(frames)
                dropped_callback_block = True
                return
            mono = raw.reshape(int(frames), channel_count)[:, channel].copy()
            adc_time_ns = _portaudio_timestamp_ns(getattr(timing, "inputBufferAdcTime", 0.0))
            current_time_ns = _portaudio_timestamp_ns(getattr(timing, "currentTime", 0.0))
            block = AudioCaptureBlock(
                samples=mono,
                first_frame_index=first_frame,
                adc_time_ns=adc_time_ns,
                stream_current_time_ns=current_time_ns,
                callback_monotonic_ns=callback_monotonic_ns,
                overflowed=bool(getattr(status, "input_overflow", False) or dropped_callback_block),
            )
            try:
                callback_blocks.put_nowait(block)
                dropped_callback_block = False
            except queue.Full:
                callback_counters["dropped_blocks"] += 1
                callback_counters["dropped_frames"] += int(frames)
                dropped_callback_block = True

        try:
            stream = self._audio.RawInputStream(
                device=index,
                samplerate=sample_rate_hz,
                channels=channel_count,
                dtype="float32",
                blocksize=block_size_frames,
                callback=capture_callback,
                **settings_kwargs,
            )
        except Exception as exc:
            mode = "WASAPI exclusive" if extra_settings is not None else "shared"
            raise AudioBackendError(
                f"Cannot create {mode} capture stream for {descriptor.name} "
                f"at {sample_rate_hz} Hz: {type(exc).__name__}: {exc}"
            ) from exc
        try:
            stream.start()
        except Exception as exc:
            cleanup_error = None
            try:
                stream.close()
            except Exception as close_exc:
                cleanup_error = close_exc
            mode = "WASAPI exclusive" if extra_settings is not None else "shared"
            detail = (
                f"; stream cleanup also failed: {type(cleanup_error).__name__}: {cleanup_error}"
                if cleanup_error is not None else ""
            )
            raise AudioBackendError(
                f"Cannot start {mode} capture stream for {descriptor.name} "
                f"at {sample_rate_hz} Hz: {type(exc).__name__}: {exc}{detail}"
            ) from exc
        return _CaptureStream(
            stream, channel_count, channel, callback_blocks, callback_counters
        )

    def open_playback(
        self,
        device_id: str,
        *,
        sample_rate_hz: int,
        channels: int,
        block_size_frames: int,
    ) -> _PlaybackStream:
        # Use the endpoint selected during the most recent UI discovery. Re-running
        # format probes here can hide a WASAPI endpoint that has just lost access,
        # preventing the same-name MME/DirectSound alias from being tried below.
        descriptor = self._output_descriptors.get(device_id)
        index = self._output_indices.get(device_id)
        if descriptor is None or index is None:
            raise AudioBackendError("Selected audio playback endpoint is no longer present.")
        if sample_rate_hz not in descriptor.sample_rates_hz:
            raise AudioBackendError("Requested sample rate is not supported by this output.")
        if channels < 1 or channels > descriptor.output_channels:
            raise AudioBackendError("Requested playback channel count is unavailable.")
        playback_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=128)
        timing_blocks: queue.Queue[AudioPlaybackTimingBlock] = queue.Queue(maxsize=128)
        counters = {
            "dropped_input_blocks": 0,
            "dropped_input_frames": 0,
            "underrun_blocks": 0,
            "underrun_frames": 0,
            "dropped_timing_blocks": 0,
        }
        frame_index = 0
        pending_samples: np.ndarray | None = None
        pending_offset = 0
        playback_state = {"finished": False}

        def playback_callback(outdata: Any, frames: int, timing: Any, status: Any) -> None:
            nonlocal frame_index, pending_samples, pending_offset
            callback_monotonic_ns = time.perf_counter_ns()
            first_frame = frame_index
            frame_index += int(frames)
            output = np.frombuffer(outdata, dtype=np.float32).reshape(int(frames), channels)
            output.fill(0.0)
            written = 0
            while written < int(frames):
                if pending_samples is None or pending_offset >= pending_samples.shape[0]:
                    try:
                        pending_samples = playback_queue.get_nowait()
                        pending_offset = 0
                    except queue.Empty:
                        break
                available = pending_samples.shape[0] - pending_offset
                count = min(available, int(frames) - written)
                output[written:written + count] = pending_samples[pending_offset:pending_offset + count]
                written += count
                pending_offset += count
            # Once the caller declares end-of-stimulus, callback zero-fill after
            # the final partial block is intentional silence, not a queue underrun.
            underrun = (
                (written < int(frames) and not playback_state["finished"])
                or bool(getattr(status, "output_underflow", False))
            )
            if underrun:
                counters["underrun_blocks"] += 1
                counters["underrun_frames"] += int(frames) - written
            timing_block = AudioPlaybackTimingBlock(
                first_frame_index=first_frame,
                frame_count=int(frames),
                dac_time_ns=_portaudio_timestamp_ns(
                    getattr(timing, "outputBufferDacTime", 0.0)
                ),
                stream_current_time_ns=_portaudio_timestamp_ns(
                    getattr(timing, "currentTime", 0.0)
                ),
                callback_monotonic_ns=callback_monotonic_ns,
                underflowed=underrun,
            )
            try:
                timing_blocks.put_nowait(timing_block)
            except queue.Full:
                counters["dropped_timing_blocks"] += 1

        # Keep same-name aliases available as runtime fallbacks. A PortAudio
        # format probe is not a guarantee that the host can actually open a
        # stream (for example, WASAPI may lose access after discovery).
        devices, hostapis = self._devices()
        selected_name = _normalise_name(descriptor.name)
        matching_endpoints = [
            (candidate_index, candidate)
            for candidate_index, candidate in enumerate(devices)
            if int(candidate.get("max_output_channels", 0)) >= channels
            and _normalise_name(str(candidate.get("name") or "")) == selected_name
        ]

        def host_api_name(device: dict[str, Any]) -> str:
            hostapi_index = int(device.get("hostapi", -1))
            if 0 <= hostapi_index < len(hostapis):
                return str(hostapis[hostapi_index].get("name", "Unknown"))
            return "Unknown"

        # PortAudio indices can change when devices are connected or removed
        # between UI discovery and stream opening. Resolve the selected endpoint
        # again by its name/host API instead of trusting a stale numeric index.
        matching_endpoints.sort(
            key=lambda pair: (
                host_api_name(pair[1]).casefold() != descriptor.host_api.casefold(),
                pair[0] != index,
                not self._is_wasapi_device(pair[1], hostapis),
                pair[0],
            )
        )
        candidates = [candidate_index for candidate_index, _ in matching_endpoints]
        stream = None
        failures: list[str] = []
        for candidate_index in candidates:
            try:
                self._audio.check_output_settings(
                    device=candidate_index,
                    channels=channels,
                    dtype="float32",
                    samplerate=sample_rate_hz,
                )
                stream = self._audio.RawOutputStream(
                    device=candidate_index,
                    samplerate=sample_rate_hz,
                    channels=channels,
                    dtype="float32",
                    blocksize=block_size_frames,
                    callback=playback_callback,
                )
                break
            except Exception as exc:
                failures.append(
                    f"PortAudio device {candidate_index}: {type(exc).__name__}: {exc}"
                )
        if stream is None:
            detail = "; ".join(failures) or "no matching playback aliases found"
            raise AudioBackendError(
                f"Could not open playback endpoint '{descriptor.name}'. {detail}"
            )
        return _PlaybackStream(
            stream, channels, playback_queue, timing_blocks, counters, playback_state
        )
