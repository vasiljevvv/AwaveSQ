"""USB-microphone capture and independent playback application ports.

AwaveSQ supports USB measurement microphones only. The microphone input is not
an arbitrary system line/mic input: infrastructure adapters must positively
identify a USB audio endpoint before exposing it through this port. Playback
is a separate output endpoint and may be the computer audio output connected
to the DSP.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True, slots=True)
class AudioInputCandidate:
    """Raw PortAudio input endpoint; visibility does not imply USB verification."""

    device_id: str
    name: str
    host_api: str
    input_channels: int
    default_sample_rate_hz: int


@dataclass(frozen=True, slots=True)
class UsbMicrophoneDescriptor:
    """Stable identity and capabilities of a verified USB measurement microphone."""

    device_id: str
    name: str
    sample_rates_hz: tuple[int, ...]
    input_channels: int
    usb_transport_id: str
    manufacturer: str | None = None
    product: str | None = None
    vendor_id: int | None = None
    product_id: int | None = None
    serial_number: str | None = None
    default_sample_rate_hz: int | None = None
    exclusive_mode_supported: bool | None = None

    def __post_init__(self) -> None:
        if not self.device_id.strip() or not self.name.strip():
            raise ValueError("USB microphone identity and name must not be empty.")
        transport_id = self.usb_transport_id.strip().upper()
        if not transport_id.startswith("USB\\VID_") or "&PID_" not in transport_id:
            raise ValueError("USB transport evidence must contain a USB VID/PID PnP identifier.")
        rates = tuple(self.sample_rates_hz)
        object.__setattr__(self, "sample_rates_hz", rates)
        if not rates or any(
            isinstance(rate, bool) or not isinstance(rate, int) or rate < 8_000
            for rate in self.sample_rates_hz
        ):
            raise ValueError("USB microphone sample rates must be non-empty valid integer rates.")
        if len(set(rates)) != len(rates):
            raise ValueError("USB microphone sample rates must be unique.")
        if (
            isinstance(self.input_channels, bool)
            or not isinstance(self.input_channels, int)
            or self.input_channels < 1
        ):
            raise ValueError("USB microphone must expose at least one input channel.")
        if self.default_sample_rate_hz is not None and (
            self.default_sample_rate_hz not in self.sample_rates_hz
        ):
            raise ValueError("Default sample rate must be one of the advertised rates.")
        if self.exclusive_mode_supported not in (None, True, False):
            raise ValueError("exclusive_mode_supported must be true, false or unknown.")
        for name, value in (("vendor_id", self.vendor_id), ("product_id", self.product_id)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 0xFFFF
            ):
                raise ValueError(f"{name} must be a 16-bit USB identifier.")
        if self.vendor_id is not None and f"VID_{self.vendor_id:04X}" not in transport_id:
            raise ValueError("USB vendor ID does not match the PnP transport evidence.")
        if self.product_id is not None and f"PID_{self.product_id:04X}" not in transport_id:
            raise ValueError("USB product ID does not match the PnP transport evidence.")


@dataclass(frozen=True, slots=True)
class AudioOutputDescriptor:
    """Playback endpoint used to feed the DSP; independent of microphone input."""

    device_id: str
    name: str
    sample_rates_hz: tuple[int, ...]
    output_channels: int
    host_api: str = "Unknown"

    def __post_init__(self) -> None:
        if not self.device_id.strip() or not self.name.strip():
            raise ValueError("Audio output identity and name must not be empty.")
        if not self.host_api.strip():
            raise ValueError("Audio output host API must not be empty.")
        rates = tuple(self.sample_rates_hz)
        object.__setattr__(self, "sample_rates_hz", rates)
        if not rates or any(
            isinstance(rate, bool) or not isinstance(rate, int) or rate < 8_000
            for rate in self.sample_rates_hz
        ):
            raise ValueError("Audio output must advertise supported sample rates.")
        if len(set(rates)) != len(rates):
            raise ValueError("Audio output sample rates must be unique.")
        if (
            isinstance(self.output_channels, bool)
            or not isinstance(self.output_channels, int)
            or self.output_channels < 1
        ):
            raise ValueError("Audio output must expose at least one output channel.")


@dataclass(frozen=True, slots=True)
class AudioCaptureBlock:
    """Immutable mono USB ADC block with PortAudio and host timing metadata."""

    samples: np.ndarray
    first_frame_index: int
    adc_time_ns: int
    stream_current_time_ns: int
    callback_monotonic_ns: int
    overflowed: bool

    def __post_init__(self) -> None:
        samples = np.array(self.samples, dtype=np.float32, copy=True)
        if samples.ndim != 1 or samples.size < 1 or not np.isfinite(samples).all():
            raise ValueError("Audio capture block must contain finite mono samples.")
        samples.setflags(write=False)
        object.__setattr__(self, "samples", samples)
        for name in ("first_frame_index", "adc_time_ns", "stream_current_time_ns", "callback_monotonic_ns"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if not isinstance(self.overflowed, bool):
            raise TypeError("overflowed must be a boolean.")


@dataclass(frozen=True, slots=True)
class AudioPlaybackTimingBlock:
    """Immutable DAC callback timing observation for one rendered output block."""

    first_frame_index: int
    frame_count: int
    dac_time_ns: int
    stream_current_time_ns: int
    callback_monotonic_ns: int
    underflowed: bool

    def __post_init__(self) -> None:
        for name in (
            "first_frame_index", "frame_count", "dac_time_ns",
            "stream_current_time_ns", "callback_monotonic_ns",
        ):
            value = getattr(self, name)
            minimum = 1 if name == "frame_count" else 0
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer greater than or equal to {minimum}.")
        if not isinstance(self.underflowed, bool):
            raise TypeError("underflowed must be a boolean.")

@runtime_checkable
class UsbMicrophoneCaptureStream(Protocol):
    """Capture stream from one verified USB measurement microphone."""

    def read(self, frame_count: int) -> tuple[np.ndarray, int]:
        """Return captured frames and backend status flags (including overruns)."""
        ...

    def read_block(self, timeout_seconds: float = 5.0) -> AudioCaptureBlock:
        """Return one callback block with ADC and host timing metadata."""
        ...


    def close(self) -> None:
        """Stop and release the capture stream."""
        ...


@runtime_checkable
class AudioPlaybackStream(Protocol):
    """Playback stream for a separately selected output endpoint."""

    def start(self) -> None:
        """Start playback after the caller has preloaded the stimulus queue."""
        ...

    def write(self, frames: np.ndarray) -> int:
        """Queue frames for callback playback; return queue-overrun status flags."""
        ...

    def read_timing_block(self, timeout_seconds: float = 5.0) -> AudioPlaybackTimingBlock:
        """Return one DAC callback timing observation."""
        ...

    def finish(self) -> None:
        """Declare end-of-stimulus; subsequent callback silence is intentional."""
        ...

    def close(self) -> None:
        """Stop and release the playback stream."""
        ...


class UsbMicrophonePort(Protocol):
    """Enumerate and open USB measurement microphones only."""

    def list_microphones(self) -> tuple[UsbMicrophoneDescriptor, ...]:
        """Return only endpoints positively identified as USB audio microphones."""
        ...

    def open_capture(
        self,
        device_id: str,
        *,
        sample_rate_hz: int,
        channel: int,
        block_size_frames: int,
    ) -> UsbMicrophoneCaptureStream:
        """Open a validated capture stream; reject unsupported modes explicitly."""
        ...


class AudioOutputPort(Protocol):
    """Enumerate and open the independent playback endpoint connected to the DSP."""

    def list_outputs(self) -> tuple[AudioOutputDescriptor, ...]:
        """Return playback endpoints with their actual capabilities."""
        ...

    def open_playback(
        self,
        device_id: str,
        *,
        sample_rate_hz: int,
        channels: int,
        block_size_frames: int,
    ) -> AudioPlaybackStream:
        """Open playback without silently changing sample rate or channel routing."""
        ...
