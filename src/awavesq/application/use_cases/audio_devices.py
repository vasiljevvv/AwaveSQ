"""Application orchestration for USB-microphone plus independent playback streams."""
from __future__ import annotations

from dataclasses import dataclass

from awavesq.application.microphone_profiles import detect_usb_microphone_profile
from awavesq.application.ports.audio import (
    AudioOutputDescriptor,
    AudioOutputPort,
    AudioPlaybackStream,
    UsbMicrophoneCaptureStream,
    UsbMicrophoneDescriptor,
    UsbMicrophonePort,
)


@dataclass(slots=True)
class MeasurementAudioSession:
    """Paired capture/playback streams with explicit independent device identities."""

    microphone: UsbMicrophoneDescriptor
    output: AudioOutputDescriptor
    sample_rate_hz: int
    microphone_channel: int
    output_channels: int
    capture_stream: UsbMicrophoneCaptureStream
    playback_stream: AudioPlaybackStream
    _closed: bool = False

    def close(self) -> None:
        """Close both streams and allow retry if either endpoint fails to release."""
        if self._closed:
            return
        primary_error: Exception | None = None
        try:
            self.playback_stream.close()
        except Exception as exc:
            primary_error = exc
        try:
            self.capture_stream.close()
        except Exception as cleanup_error:
            if primary_error is None:
                primary_error = cleanup_error
            elif hasattr(primary_error, "add_note"):
                primary_error.add_note(
                    f"Capture stream cleanup also failed: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )
        if primary_error is not None:
            raise primary_error
        self._closed = True

    def __enter__(self) -> MeasurementAudioSession:
        if self._closed:
            raise RuntimeError("Measurement audio session is already closed.")
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


class OpenMeasurementAudioSession:
    """Validate device capabilities and open a USB mic plus independent DSP output."""

    def __init__(
        self,
        microphone_port: UsbMicrophonePort,
        output_port: AudioOutputPort,
    ) -> None:
        self._microphone_port = microphone_port
        self._output_port = output_port

    def execute(
        self,
        *,
        microphone_id: str,
        output_id: str,
        sample_rate_hz: int,
        microphone_channel: int = 0,
        output_channels: int = 2,
        block_size_frames: int = 1_024,
    ) -> MeasurementAudioSession:
        if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int) or sample_rate_hz < 8_000:
            raise ValueError("Sample rate must be an integer of at least 8000 Hz.")
        if isinstance(microphone_channel, bool) or not isinstance(microphone_channel, int) or microphone_channel < 0:
            raise ValueError("Microphone channel must be a non-negative integer.")
        if isinstance(output_channels, bool) or not isinstance(output_channels, int) or output_channels < 1:
            raise ValueError("Output channel count must be a positive integer.")
        if isinstance(block_size_frames, bool) or not isinstance(block_size_frames, int) or block_size_frames < 1:
            raise ValueError("Block size must be a positive integer.")

        microphones = {
            device.device_id: device for device in self._microphone_port.list_microphones()
        }
        outputs = {
            device.device_id: device for device in self._output_port.list_outputs()
        }
        microphone = microphones.get(microphone_id)
        output = outputs.get(output_id)
        if microphone is None:
            raise ValueError("Selected USB measurement microphone is unavailable.")
        if output is None:
            raise ValueError("Selected audio playback endpoint is unavailable.")
        if sample_rate_hz not in microphone.sample_rates_hz:
            raise ValueError("Selected USB microphone does not support the requested sample rate.")
        profile = detect_usb_microphone_profile(microphone)
        if profile is not None and sample_rate_hz != profile.native_sample_rate_hz:
            raise ValueError(
                f"{profile.display_name} requires native {profile.native_sample_rate_hz} Hz capture."
            )
        if profile is not None and microphone_channel >= profile.channels:
            raise ValueError(
                f"{profile.display_name} exposes only {profile.channels} measurement channel."
            )
        if profile is not None and microphone.exclusive_mode_supported is not True:
            raise ValueError(
                f"{profile.display_name} requires verified WASAPI exclusive mode for native capture."
            )
        if sample_rate_hz not in output.sample_rates_hz:
            raise ValueError("Selected playback endpoint does not support the requested sample rate.")
        if microphone_channel >= microphone.input_channels:
            raise ValueError("Selected channel is not available on the USB microphone.")
        if output_channels > output.output_channels:
            raise ValueError("Requested playback channel count exceeds output capabilities.")

        capture = self._microphone_port.open_capture(
            microphone_id,
            sample_rate_hz=sample_rate_hz,
            channel=microphone_channel,
            block_size_frames=block_size_frames,
        )
        try:
            playback = self._output_port.open_playback(
                output_id,
                sample_rate_hz=sample_rate_hz,
                channels=output_channels,
                block_size_frames=block_size_frames,
            )
        except Exception as exc:
            try:
                capture.close()
            except Exception as cleanup_error:
                if hasattr(exc, "add_note"):
                    exc.add_note(
                        f"USB microphone cleanup after playback-open failure also failed: "
                        f"{type(cleanup_error).__name__}: {cleanup_error}"
                    )
            raise

        return MeasurementAudioSession(
            microphone=microphone,
            output=output,
            sample_rate_hz=sample_rate_hz,
            microphone_channel=microphone_channel,
            output_channels=output_channels,
            capture_stream=capture,
            playback_stream=playback,
        )
