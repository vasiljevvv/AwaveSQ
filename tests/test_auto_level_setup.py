from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from awavesq.application.use_cases.auto_level_setup import AutoLevelSetup


def _measurement(*, amplitude: float, passed: bool, valid: int = 20, total: int = 20):
    samples = np.full(48_000, amplitude, dtype=np.float32)
    return SimpleNamespace(
        active=SimpleNamespace(measured_samples=samples),
        noise=SimpleNamespace(passed=passed, valid_band_count=valid, total_band_count=total),
    )


def test_auto_level_increases_probe_until_snr_passes_and_preserves_headroom():
    calls = []

    def probe(channel, level):
        calls.append((channel, level))
        if level == -30.0:
            return _measurement(amplitude=0.0001, passed=False)
        if level == -24.0:
            return _measurement(amplitude=0.1, passed=True)
        return _measurement(amplitude=0.2, passed=True)

    result = AutoLevelSetup().execute((0,), probe)

    assert calls == [(0, -30.0), (0, -24.0), (0, -18.0)]
    assert result.passed
    assert result.channels[0].playback_level_dbfs == -18.0
    assert result.channels[0].headroom_db == pytest.approx(13.9794, abs=1e-3)
    assert result.channels[0].attempts == 3
    assert result.microphone_hardware_gain_status == "not_exposed"
    assert result.microphone_hardware_gain_db is None


def test_auto_level_reduces_playback_if_recording_peak_exceeds_headroom_limit():
    calls = []

    def probe(channel, level):
        calls.append(level)
        amplitude = 0.8 if level == -30.0 else 0.4
        return _measurement(amplitude=amplitude, passed=True)

    result = AutoLevelSetup().execute((1,), probe)

    assert calls == [-30.0, -36.0]
    assert result.passed
    assert result.channels[0].playback_level_dbfs == -36.0
    assert result.channels[0].headroom_db > 6.0


def test_auto_level_enforces_configured_minimum_headroom_not_only_peak_ceiling():
    calls = []

    def probe(channel, level):
        calls.append(level)
        amplitude = 0.4 if level == -30.0 else 0.25
        return _measurement(amplitude=amplitude, passed=True)

    result = AutoLevelSetup(minimum_headroom_db=12.0).execute((0,), probe)

    assert calls == [-30.0, -36.0]
    assert result.passed
    assert result.channels[0].headroom_db >= 12.0


def test_auto_level_fails_closed_when_snr_cannot_be_met_at_safe_maximum():
    def probe(channel, level):
        return _measurement(amplitude=0.01, passed=False)

    with pytest.raises(RuntimeError, match="SNR or ADC headroom"):
        AutoLevelSetup(
            start_level_dbfs=-18.0,
            minimum_level_dbfs=-18.0,
            maximum_level_dbfs=-12.0,
        ).execute((0,), probe)


def test_auto_level_reduces_stimulus_after_clipped_recording():
    calls = []

    def probe(channel, level):
        calls.append(level)
        amplitude = 1.0 if level == -30.0 else 0.4
        return _measurement(amplitude=amplitude, passed=True)

    result = AutoLevelSetup().execute((0,), probe)

    assert calls == [-30.0, -36.0]
    assert result.passed
    assert result.channels[0].headroom_db > 6.0


def test_auto_level_checks_unique_channels_and_bounds():
    with pytest.raises(ValueError, match="unique"):
        AutoLevelSetup().execute((0, 0), lambda *_: None)
    with pytest.raises(ValueError, match="non-negative"):
        AutoLevelSetup().execute((-1,), lambda *_: None)
