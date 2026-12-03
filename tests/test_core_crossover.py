import numpy as np
import pytest

from awavesq.core.crossover import acoustic_crossover_target, synthesize_acoustic_crossover
from awavesq.core.filters import frequency_response, high_pass, magnitude_db


def test_linkwitz_riley_fourth_order_is_minus_six_db_at_crossover() -> None:
    target = acoustic_crossover_target(np.array([1_000.0]), 1_000.0, 4, "lowpass", "LR")
    assert target[0] == pytest.approx(0.5, abs=1e-12)


def test_butterworth_target_is_minus_three_db_at_crossover() -> None:
    target = acoustic_crossover_target(np.array([1_000.0]), 1_000.0, 4, "highpass", "Butterworth")
    assert target[0] == pytest.approx(1.0 / np.sqrt(2.0), abs=1e-12)


@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_linkwitz_riley_target_has_expected_ordered_rolloff(order: int) -> None:
    frequencies = np.array([500.0, 1_000.0, 2_000.0])
    target = acoustic_crossover_target(frequencies, 1_000.0, order, "lowpass", "LR")
    assert target[0] > target[1] > target[2]


def test_acoustic_target_rejects_invalid_order_and_alignment() -> None:
    with pytest.raises(ValueError, match="orders"):
        acoustic_crossover_target(np.array([1_000.0]), 1_000.0, 3)
    with pytest.raises(ValueError, match="Alignment"):
        acoustic_crossover_target(np.array([1_000.0]), 1_000.0, 4, "bandpass")


def test_acoustic_target_rejects_zero_or_non_monotonic_frequency_axis() -> None:
    with pytest.raises(ValueError, match="positive"):
        acoustic_crossover_target(np.array([0.0, 1_000.0]), 1_000.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        acoustic_crossover_target(np.array([500.0, 500.0, 1_000.0]), 1_000.0)


def test_synthesize_lr_highpass_returns_only_stable_iir_biquads() -> None:
    sample_rate = 48_000
    frequencies = np.geomspace(100.0, 18_000.0, 700)
    measured = np.zeros_like(frequencies)
    # A measured acoustic response with an existing LR4 high-pass shape.
    source = (high_pass(sample_rate, 1_000.0), high_pass(sample_rate, 1_000.0))
    measured += magnitude_db(frequency_response(source, frequencies, sample_rate))
    result = synthesize_acoustic_crossover(
        frequencies, measured, sample_rate, 1_000.0,
        acoustic_order=4, alignment="highpass", family="Linkwitz-Riley",
        reference_band_hz=(3_000.0, 8_000.0),
    )
    assert result.success
    assert len(result.filters) == 2
    assert all(isinstance(section, type(source[0])) for section in result.filters)
    assert np.all(np.isfinite(result.predicted_db))
    assert result.error_rms_db < 1.0


def test_synthesize_crossover_preserves_absolute_measured_level() -> None:
    frequencies = np.geomspace(100.0, 18_000.0, 500)
    measured = np.full_like(frequencies, 4.5)
    result = synthesize_acoustic_crossover(
        frequencies, measured, 48_000, 1_000.0, 4, "highpass",
        reference_band_hz=(3_000.0, 8_000.0),
    )
    # Predicted response remains the measured absolute level plus IIR response.
    assert np.median(result.predicted_db[frequencies > 8_000.0]) == pytest.approx(4.5, abs=0.1)


@pytest.mark.parametrize("bad_rate", [True, "48000", float("nan")])
def test_synthesize_crossover_rejects_invalid_sample_rate(bad_rate) -> None:
    frequencies = np.geomspace(100.0, 18_000.0, 100)
    with pytest.raises((TypeError, ValueError)):
        synthesize_acoustic_crossover(frequencies, np.zeros_like(frequencies), bad_rate, 1_000.0)
