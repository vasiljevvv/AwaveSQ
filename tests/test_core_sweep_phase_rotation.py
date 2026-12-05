"""Focused tests for the DSP's six-degree phase rotation control."""
import numpy as np
import pytest

from awavesq.core import sweep


def _analysis(magnitude_db: float, phase_rad: float = 0.0) -> sweep.SweepAnalysis:
    frequencies = np.geomspace(100.0, 10_000.0, 300)
    return sweep.SweepAnalysis(
        frequencies_hz=frequencies,
        magnitude_db=np.full(frequencies.size, magnitude_db),
        phase_rad=np.full(frequencies.size, phase_rad),
        group_delay_ms=np.zeros(frequencies.size),
        impulse_response=np.zeros(64),
        impulse_time_seconds=np.arange(64) / 48_000,
        arrival_delay_ms=0.0,
        clock_drift_ppm=0.0,
        timing_markers=sweep.TimingMarkers(0, 1, 1, 1, 0.0, 1.0, 1.0),
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )


def test_coherent_sum_rejects_phase_rotation_outside_six_degree_grid() -> None:
    analyses = {"a": _analysis(0.0), "b": _analysis(0.0)}
    with pytest.raises(ValueError, match="шагом 6"):
        sweep.coherent_sum_responses(
            analyses,
            frequency_min_hz=200.0,
            frequency_max_hz=8_000.0,
            points=128,
            phase_rotation_deg={"b": 6.00005},
        )


def test_coherent_sum_applies_six_degree_phase_rotation() -> None:
    result = sweep.coherent_sum_responses(
        {"a": _analysis(0.0), "b": _analysis(0.0)},
        frequency_min_hz=200.0,
        frequency_max_hz=8_000.0,
        points=128,
        phase_rotation_deg={"b": 6.0},
    )
    expected = 20.0 * np.log10(abs(1.0 + np.exp(1j * np.deg2rad(6.0))))
    np.testing.assert_allclose(result.magnitude_db, expected, atol=1e-10)
