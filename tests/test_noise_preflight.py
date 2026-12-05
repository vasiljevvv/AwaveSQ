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


def test_noise_preflight_rejects_boolean_margin_threshold():
    samples = np.zeros(65_536, dtype=np.float64)
    with pytest.raises(TypeError, match="real numeric value"):
        analyze_ambient_noise_margin(
            samples, samples * 2.0, 48_000, recommended_margin_db=True
        )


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



def test_usb_ambient_noise_capture_returns_exact_immutable_duration():
    from awavesq.application.ports.audio import (
        AudioCaptureBlock,
        AudioOutputDescriptor,
        UsbMicrophoneDescriptor,
    )
    from awavesq.application.use_cases.audio_devices import MeasurementAudioSession
    from awavesq.application.use_cases.noise_preflight import CaptureAmbientNoise

    class Capture:
        def __init__(self):
            self.index = 0
            self.diagnostics = type("Diagnostics", (), {
                "dropped_blocks": 0, "dropped_frames": 0, "malformed_blocks": 0
            })()

        def read_block(self, timeout_seconds=5.0):
            first = self.index * 256
            self.index += 1
            timestamp = 1_000_000_000 + first * 125_000
            return AudioCaptureBlock(
                samples=np.full(256, 1e-4, dtype=np.float32),
                first_frame_index=first,
                adc_time_ns=timestamp + 1,
                stream_current_time_ns=timestamp + 1,
                callback_monotonic_ns=2_000_000_000 + timestamp,
                overflowed=False,
            )

    class Playback:
        pass

    microphone = UsbMicrophoneDescriptor(
        device_id="usb-em01", name="USB measurement mic",
        sample_rates_hz=(8_000,), input_channels=1,
        usb_transport_id=r"USB\VID_1234&PID_5678\SERIAL",
    )
    output = AudioOutputDescriptor(
        device_id="dsp-out", name="DSP output",
        sample_rates_hz=(8_000,), output_channels=2,
    )
    session = MeasurementAudioSession(
        microphone=microphone, output=output, sample_rate_hz=8_000,
        microphone_channel=0, output_channels=2,
        capture_stream=Capture(), playback_stream=Playback(),
    )
    result = CaptureAmbientNoise().execute(
        session,
        duration_seconds=1.0,
        block_size_frames=256,
        analog_gain_db=0.0,
        calibration_file_sha256="b" * 64,
        orientation_degrees=90,
    )
    assert result.sample_count == 8_000
    assert result.samples.size == 8_000
    assert result.duration_seconds == 1.0
    assert result.metadata.microphone_device_id == "usb-em01"
    assert result.metadata.calibration_file_sha256 == "b" * 64
    assert result.metadata.orientation_degrees == 90
    assert not result.samples.flags.writeable


def test_usb_ambient_noise_capture_rejects_clipping_and_frame_gaps():
    from awavesq.application.ports.audio import (
        AudioCaptureBlock,
        AudioOutputDescriptor,
        UsbMicrophoneDescriptor,
    )
    from awavesq.application.use_cases.audio_devices import MeasurementAudioSession
    from awavesq.application.use_cases.noise_preflight import CaptureAmbientNoise

    class Capture:
        def __init__(self, blocks):
            self.blocks = iter(blocks)
            self.diagnostics = type("Diagnostics", (), {
                "dropped_blocks": 0, "dropped_frames": 0, "malformed_blocks": 0
            })()

        def read_block(self, timeout_seconds=5.0):
            return next(self.blocks)

    class Playback:
        pass

    microphone = UsbMicrophoneDescriptor(
        device_id="usb-mic", name="USB mic", sample_rates_hz=(8_000,),
        input_channels=1, usb_transport_id=r"USB\VID_1234&PID_5678\SERIAL",
    )
    output = AudioOutputDescriptor(
        device_id="out", name="out", sample_rates_hz=(8_000,), output_channels=2,
    )

    def block(first, value):
        return AudioCaptureBlock(
            samples=np.full(256, value, dtype=np.float32),
            first_frame_index=first,
            adc_time_ns=first * 125_000 + 1,
            stream_current_time_ns=first * 125_000 + 1,
            callback_monotonic_ns=2_000_000_000 + first * 125_000,
            overflowed=False,
        )

    def session(blocks):
        return MeasurementAudioSession(
            microphone=microphone, output=output, sample_rate_hz=8_000,
            microphone_channel=0, output_channels=2,
            capture_stream=Capture(blocks), playback_stream=Playback(),
        )

    gap_blocks = [block(i * 256, 1e-4) for i in range(32)]
    gap_blocks[2] = block(3 * 256, 1e-4)
    with pytest.raises(RuntimeError, match="frame-index discontinuity"):
        CaptureAmbientNoise().execute(
            session(gap_blocks), duration_seconds=1.0, block_size_frames=256
        )

    clipped_blocks = [block(i * 256, 0.0) for i in range(32)]
    clipped_blocks[0] = block(0, 1.0)
    with pytest.raises(RuntimeError, match="clipped"):
        CaptureAmbientNoise().execute(
            session(clipped_blocks), duration_seconds=1.0, block_size_frames=256
        )


def test_ambient_noise_capture_honours_cooperative_cancellation():
    from concurrent.futures import CancelledError
    from threading import Event
    from types import SimpleNamespace

    from awavesq.application.use_cases.noise_preflight import CaptureAmbientNoise

    cancel = Event()

    class Capture:
        def read_block(self, timeout_seconds):
            cancel.set()
            return SimpleNamespace(
                samples=np.zeros(4, dtype=np.float32),
                overflowed=False,
                first_frame_index=0,
                adc_time_ns=1,
            )

    session = SimpleNamespace(
        microphone=SimpleNamespace(device_id="usb-em01"),
        microphone_channel=0,
        sample_rate_hz=8_000,
        capture_stream=Capture(),
    )

    with pytest.raises(CancelledError, match="Ambient-noise capture cancelled"):
        CaptureAmbientNoise().execute(
            session,
            duration_seconds=1.0,
            block_size_frames=4,
            cancel_event=cancel,
        )
