from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from awavesq.application.use_cases.acoustic_preflight import RunAcousticPreflight
from awavesq.application.use_cases.noise_preflight import NoiseCaptureMetadata


class FakeBackgroundCapture:
    def __init__(self) -> None:
        self.kwargs = None

    def execute(self, session, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            samples=np.zeros(session.sample_rate_hz, dtype=np.float32),
            metadata=NoiseCaptureMetadata(
                microphone_device_id=session.microphone.device_id,
                input_channel=session.microphone_channel,
                sample_rate_hz=session.sample_rate_hz,
                analog_gain_db=kwargs["analog_gain_db"],
                calibration_file_sha256=kwargs["calibration_file_sha256"],
                orientation_degrees=kwargs["orientation_degrees"],
            ),
        )


class FakeActiveAcquisition:
    def __init__(self, *, clipped: bool = False) -> None:
        self.kwargs = None
        self.clipped = clipped

    def execute(self, session, periodic_samples, **kwargs):
        self.kwargs = kwargs
        samples = np.zeros(session.sample_rate_hz, dtype=np.float32)
        if self.clipped:
            samples[0] = 1.0
        return SimpleNamespace(
            measured_samples=samples,
            microphone_device_id=session.microphone.device_id,
            microphone_channel=session.microphone_channel,
            sample_rate_hz=session.sample_rate_hz,
            analog_gain_db=kwargs["analog_gain_db"],
            calibration_file_sha256=kwargs["calibration_file_sha256"],
            orientation_degrees=kwargs["orientation_degrees"],
        )


class FakeNoiseComparison:
    def __init__(self, *, passed: bool = True) -> None:
        self.kwargs = None
        self.passed = passed

    def execute(self, background, active, background_metadata, active_metadata, **kwargs):
        self.kwargs = kwargs
        assert background_metadata == active_metadata
        return SimpleNamespace(passed=self.passed)


def _session():
    return SimpleNamespace(
        sample_rate_hz=48_000,
        output_channels=2,
        microphone=SimpleNamespace(device_id="usb-mic-serial-01"),
        microphone_channel=0,
    )


def test_acoustic_preflight_runs_quiet_baseline_then_active_periodic_probe():
    background = FakeBackgroundCapture()
    active = FakeActiveAcquisition()
    comparison = FakeNoiseComparison(passed=True)
    use_case = RunAcousticPreflight(
        capture_background=background,
        acquire_active=active,
        compare_noise=comparison,
    )

    result = use_case.execute(
        _session(),
        active_output_channel=1,
        analog_gain_db=0.0,
        calibration_file_sha256="a" * 64,
        orientation_degrees=90,
        background_duration_seconds=1.0,
        active_duration_seconds=1.0,
        segment_length_samples=1024,
        hop_length_samples=512,
    )

    assert result.passed
    assert background.kwargs["duration_seconds"] == 1.0
    assert active.kwargs["active_output_channel"] == 1
    assert active.kwargs["calibration_file_sha256"] == "a" * 64
    assert comparison.kwargs["required_margin_db"] == 30.0
    assert comparison.kwargs["working_band_hz"] == (20.0, 20_000.0)


def test_acoustic_preflight_rejects_output_clipping():
    use_case = RunAcousticPreflight(
        capture_background=FakeBackgroundCapture(),
        acquire_active=FakeActiveAcquisition(clipped=True),
        compare_noise=FakeNoiseComparison(),
    )

    with pytest.raises(RuntimeError, match="clipped"):
        use_case.execute(
            _session(),
            active_output_channel=0,
            background_duration_seconds=1.0,
            active_duration_seconds=1.0,
            segment_length_samples=1024,
            hop_length_samples=512,
        )


def test_acoustic_preflight_rejects_invalid_output_channel():
    use_case = RunAcousticPreflight(
        capture_background=FakeBackgroundCapture(),
        acquire_active=FakeActiveAcquisition(),
        compare_noise=FakeNoiseComparison(),
    )

    with pytest.raises(ValueError, match="output channel"):
        use_case.execute(_session(), active_output_channel=2)
