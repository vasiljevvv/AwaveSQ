from __future__ import annotations

import numpy as np
import pytest

from awavesq.application.use_cases.capture_level_monitor import CaptureLevelMonitor


def test_capture_level_monitor_accumulates_peak_rms_and_headroom_across_blocks():
    monitor = CaptureLevelMonitor()
    monitor.update(np.array([0.1, -0.1], dtype=np.float32))
    monitor.update(np.array([0.5, -0.25], dtype=np.float32))

    metrics = monitor.metrics()

    assert metrics.sample_count == 4
    assert metrics.block_count == 2
    assert metrics.peak_dbfs == pytest.approx(20.0 * np.log10(0.5))
    assert metrics.rms_dbfs == pytest.approx(20.0 * np.log10(np.sqrt((0.01 + 0.01 + 0.25 + 0.0625) / 4)))
    assert metrics.headroom_db == pytest.approx(-metrics.peak_dbfs)
    assert metrics.clipped_sample_count == 0
    assert metrics.passed


def test_capture_level_monitor_counts_near_clipping_and_actual_clipping():
    monitor = CaptureLevelMonitor()
    monitor.update(np.array([0.5, 0.8, 1.0, -1.2], dtype=np.float32))

    metrics = monitor.metrics()

    assert metrics.near_clipping_sample_count == 3
    assert metrics.clipped_sample_count == 2
    assert metrics.clipped_fraction == pytest.approx(0.5)
    assert metrics.near_clipping_fraction == pytest.approx(0.75)
    assert not metrics.passed


def test_capture_level_monitor_rejects_empty_or_non_finite_blocks():
    monitor = CaptureLevelMonitor()
    with pytest.raises(ValueError, match="non-empty mono"):
        monitor.update(np.array([], dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        monitor.update(np.array([0.1, np.nan], dtype=np.float32))
    with pytest.raises(RuntimeError, match="No ADC samples"):
        monitor.metrics()
