import numpy as np
import pytest

from awavesq.application.use_cases.phase_alignment import AnalyzeCrossoverPair
from awavesq.core.sweep import SweepAnalysis, TimingMarkers


def _analysis(*, phase_rad: float = 0.0, arrival_delay_ms: float = 0.0) -> SweepAnalysis:
    frequencies = np.linspace(500.0, 1_500.0, 101)
    markers = TimingMarkers(
        first_sample=0,
        second_sample=1_000,
        expected_separation_samples=1_000,
        observed_separation_samples=1_000,
        drift_ppm=0.0,
        correlation_first=1.0,
        correlation_second=1.0,
    )
    return SweepAnalysis(
        frequencies_hz=frequencies,
        magnitude_db=np.zeros_like(frequencies),
        phase_rad=np.full_like(frequencies, phase_rad),
        group_delay_ms=np.zeros_like(frequencies),
        impulse_response=np.ones(8),
        impulse_time_seconds=np.arange(8) / 48_000,
        arrival_delay_ms=arrival_delay_ms,
        clock_drift_ppm=0.0,
        timing_markers=markers,
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )


def _at_crossover(result):
    index = int(np.argmin(np.abs(result.summed_response.frequencies_hz - 1_000.0)))
    return result.summed_response.magnitude_db[index]


def test_pair_alignment_accounts_for_reference_phase_rotation() -> None:
    result = AnalyzeCrossoverPair().execute(
        {"reference": _analysis(), "measured": _analysis()},
        reference_channel_id="reference",
        measured_channel_id="measured",
        crossover_frequency_hz=1_000.0,
        phase_rotation_deg={"reference": 90.0},
        points=513,
    )
    assert result.alignment.delay_to_add_to_reference_ms == pytest.approx(0.25)
    assert _at_crossover(result) == pytest.approx(20.0 * np.log10(2.0), abs=1e-8)


def test_pair_alignment_accounts_for_measured_channel_polarity_inversion() -> None:
    result = AnalyzeCrossoverPair().execute(
        {"reference": _analysis(), "measured": _analysis()},
        reference_channel_id="reference",
        measured_channel_id="measured",
        crossover_frequency_hz=1_000.0,
        polarity_inverted={"measured": True},
        points=513,
    )
    assert result.alignment.delay_to_add_to_reference_ms == pytest.approx(-0.5)
    assert _at_crossover(result) == pytest.approx(20.0 * np.log10(2.0), abs=1e-8)


def test_pair_alignment_rejects_non_boolean_polarity_before_recommending_delay() -> None:
    with pytest.raises(TypeError, match="booleans"):
        AnalyzeCrossoverPair().execute(
            {"reference": _analysis(), "measured": _analysis()},
            reference_channel_id="reference",
            measured_channel_id="measured",
            crossover_frequency_hz=1_000.0,
            polarity_inverted={"reference": 1},
        )


@pytest.mark.parametrize("rotation", [True, "90", 7.0, float("nan"), 366.0])
def test_pair_alignment_rejects_invalid_phase_rotation_before_recommending_delay(rotation) -> None:
    with pytest.raises((TypeError, ValueError), match="Phase rotation|phase rotation"):
        AnalyzeCrossoverPair().execute(
            {"reference": _analysis(), "measured": _analysis()},
            reference_channel_id="reference",
            measured_channel_id="measured",
            crossover_frequency_hz=1_000.0,
            phase_rotation_deg={"reference": rotation},
        )


def test_pair_alignment_rejects_recommendation_that_exceeds_absolute_a10d_delay() -> None:
    with pytest.raises(ValueError, match="абсолютный диапазон задержки"):
        AnalyzeCrossoverPair().execute(
            {"reference": _analysis(), "measured": _analysis()},
            reference_channel_id="reference",
            measured_channel_id="measured",
            crossover_frequency_hz=1_000.0,
            phase_rotation_deg={"reference": 90.0},
            current_delays_ms={"reference": 14.9, "measured": 0.0},
        )


def test_pair_sum_preview_includes_existing_absolute_delays() -> None:
    result = AnalyzeCrossoverPair().execute(
        {"reference": _analysis(), "measured": _analysis()},
        reference_channel_id="reference",
        measured_channel_id="measured",
        crossover_frequency_hz=1_000.0,
        phase_rotation_deg={"reference": 90.0},
        current_delays_ms={"reference": 2.0, "measured": 1.1},
        points=513,
    )
    assert result.alignment.delay_to_add_to_reference_ms == pytest.approx(0.25)
    assert _at_crossover(result) == pytest.approx(20.0 * np.log10(2.0), abs=1e-8)


@pytest.mark.parametrize("delay", [-0.1, 15.1, True, float("nan")])
def test_pair_alignment_rejects_invalid_current_a10d_delay(delay) -> None:
    with pytest.raises((TypeError, ValueError), match="Current delay"):
        AnalyzeCrossoverPair().execute(
            {"reference": _analysis(), "measured": _analysis()},
            reference_channel_id="reference",
            measured_channel_id="measured",
            crossover_frequency_hz=1_000.0,
            current_delays_ms={"reference": delay},
        )

