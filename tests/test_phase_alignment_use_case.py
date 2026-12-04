import numpy as np
from dataclasses import replace
import pytest

from awavesq.application.use_cases.phase_alignment import AnalyzeCrossoverPair
from awavesq.core.sweep import SweepAnalysis, TimingMarkers


def _sweep(delay_ms: float) -> SweepAnalysis:
    frequencies = np.linspace(100.0, 4_000.0, 1_951)
    delay_seconds = delay_ms / 1000.0
    phase = -2.0 * np.pi * frequencies * delay_seconds
    return SweepAnalysis(
        frequencies_hz=frequencies,
        magnitude_db=np.zeros(frequencies.size),
        phase_rad=phase,
        group_delay_ms=np.full(frequencies.size, delay_ms),
        impulse_response=np.zeros(64),
        impulse_time_seconds=np.arange(64) / 48_000.0,
        arrival_delay_ms=delay_ms,
        clock_drift_ppm=0.0,
        timing_markers=TimingMarkers(0, 48_000, 48_000, 48_000, 0.0, 1.0, 1.0),
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )


def test_pair_analysis_aligns_pure_delays_and_predicts_coherent_sum() -> None:
    result = AnalyzeCrossoverPair().execute(
        {"midbass": _sweep(2.0), "wideband": _sweep(3.0)},
        reference_channel_id="midbass",
        measured_channel_id="wideband",
        crossover_frequency_hz=1_000.0,
        octave_width=1.0,
        points=512,
    )
    assert result.alignment.delay_to_add_to_reference_ms == pytest.approx(1.0)
    assert abs(result.alignment.residual_phase_deg) < 1e-8
    np.testing.assert_allclose(
        result.summed_response.magnitude_db,
        20.0 * np.log10(2.0),
        atol=1e-8,
    )


def test_pair_analysis_handles_negative_reference_delay_recommendation() -> None:
    result = AnalyzeCrossoverPair().execute(
        {"midbass": _sweep(3.0), "wideband": _sweep(2.0)},
        reference_channel_id="midbass",
        measured_channel_id="wideband",
        crossover_frequency_hz=1_000.0,
        points=512,
    )
    assert result.alignment.delay_to_add_to_reference_ms == pytest.approx(-1.0)
    np.testing.assert_allclose(
        result.summed_response.magnitude_db,
        20.0 * np.log10(2.0),
        atol=1e-8,
    )


def test_pair_analysis_rejects_missing_or_same_channel() -> None:
    analyses = {"midbass": _sweep(2.0)}
    with pytest.raises(ValueError, match="different"):
        AnalyzeCrossoverPair().execute(
            analyses,
            reference_channel_id="midbass",
            measured_channel_id="midbass",
            crossover_frequency_hz=1_000.0,
        )
    with pytest.raises(ValueError, match="Missing Sweep"):
        AnalyzeCrossoverPair().execute(
            analyses,
            reference_channel_id="midbass",
            measured_channel_id="wideband",
            crossover_frequency_hz=1_000.0,
        )



def test_pair_analysis_rejects_different_timing_reference_or_session() -> None:
    reference = _sweep(2.0)
    different_reference = replace(_sweep(3.0), timing_reference_id="other_reference")
    with pytest.raises(ValueError, match="разные временные"):
        AnalyzeCrossoverPair().execute(
            {"midbass": reference, "wideband": different_reference},
            reference_channel_id="midbass",
            measured_channel_id="wideband",
            crossover_frequency_hz=1_000.0,
        )

    different_session = replace(_sweep(3.0), timing_session_id="session-002")
    with pytest.raises(ValueError, match="разные временные"):
        AnalyzeCrossoverPair().execute(
            {"midbass": reference, "wideband": different_session},
            reference_channel_id="midbass",
            measured_channel_id="wideband",
            crossover_frequency_hz=1_000.0,
        )


def test_pair_analysis_rejects_unknown_timing_identity() -> None:
    unknown = replace(_sweep(3.0), timing_reference_id=None, timing_session_id=None)
    with pytest.raises(ValueError, match="отсутствует ID временной опоры"):
        AnalyzeCrossoverPair().execute(
            {"midbass": _sweep(2.0), "wideband": unknown},
            reference_channel_id="midbass",
            measured_channel_id="wideband",
            crossover_frequency_hz=1_000.0,
        )



def test_pair_analysis_rejects_relative_delay_beyond_a10d_limit() -> None:
    with pytest.raises(ValueError, match="превышает доступный диапазон 0…15 ms"):
        AnalyzeCrossoverPair().execute(
            {"midbass": _sweep(0.0), "wideband": _sweep(16.0)},
            reference_channel_id="midbass",
            measured_channel_id="wideband",
            crossover_frequency_hz=1_000.0,
        )
