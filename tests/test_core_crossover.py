import numpy as np
import pytest

from awavesq.core.crossover import (
    _design_lr_sections,
    design_electrical_crossover,
    acoustic_bandpass_target,
    acoustic_crossover_target,
    synthesize_acoustic_bandpass,
    synthesize_acoustic_crossover,
)
from awavesq.core.filters import frequency_response, high_pass, low_pass, magnitude_db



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

def test_bandpass_target_is_product_of_highpass_and_lowpass_targets() -> None:
    frequencies = np.geomspace(100.0, 10_000.0, 300)
    combined = acoustic_bandpass_target(frequencies, 500.0, 4, 4_000.0, 4, "LR")
    high = acoustic_crossover_target(frequencies, 500.0, 4, "highpass", "LR")
    low = acoustic_crossover_target(frequencies, 4_000.0, 4, "lowpass", "LR")
    np.testing.assert_allclose(combined, high * low, rtol=1e-13, atol=1e-13)


def test_joint_lr_bandpass_synthesis_recovers_both_edges() -> None:
    sample_rate = 48_000
    frequencies = np.geomspace(100.0, 18_000.0, 900)
    source = (
        high_pass(sample_rate, 500.0),
        high_pass(sample_rate, 500.0),
        low_pass(sample_rate, 4_000.0),
        low_pass(sample_rate, 4_000.0),
    )
    measured = magnitude_db(frequency_response(source, frequencies, sample_rate))
    result = synthesize_acoustic_bandpass(
        frequencies, measured, sample_rate, 500.0, 4, 4_000.0, 4,
        family="Linkwitz-Riley", reference_band_hz=(1_000.0, 2_500.0),
    )
    assert result.success
    assert len(result.filters) == 4
    assert result.error_rms_db < 0.5
    assert np.all(np.isfinite(result.predicted_db))


def test_joint_bandpass_preserves_absolute_passband_level() -> None:
    sample_rate = 48_000
    frequencies = np.geomspace(100.0, 18_000.0, 700)
    source = (
        high_pass(sample_rate, 500.0),
        high_pass(sample_rate, 500.0),
        low_pass(sample_rate, 4_000.0),
        low_pass(sample_rate, 4_000.0),
    )
    measured = 6.0 + magnitude_db(frequency_response(source, frequencies, sample_rate))
    result = synthesize_acoustic_bandpass(
        frequencies, measured, sample_rate, 500.0, 4, 4_000.0, 4,
        reference_band_hz=(1_000.0, 2_500.0),
    )
    midband = (frequencies >= 1_500.0) & (frequencies <= 2_000.0)
    assert np.median(result.predicted_db[midband]) == pytest.approx(
        np.median(measured[midband]), abs=0.1
    )


@pytest.mark.parametrize(
    "hp,lp,hp_order,lp_order",
    [(4_000.0, 500.0, 4, 4), (500.0, 4_000.0, 3, 4)],
)
def test_joint_bandpass_rejects_invalid_edges_and_orders(hp, lp, hp_order, lp_order) -> None:
    frequencies = np.geomspace(100.0, 18_000.0, 100)
    with pytest.raises(ValueError):
        synthesize_acoustic_bandpass(
            frequencies, np.zeros_like(frequencies), 48_000,
            hp, hp_order, lp, lp_order,
        )


@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_linkwitz_riley_targets_are_minus_six_db_at_crossover(order: int) -> None:
    target_lp = acoustic_crossover_target(
        np.array([1_000.0]), 1_000.0, order, "lowpass", "LR"
    )
    target_hp = acoustic_crossover_target(
        np.array([1_000.0]), 1_000.0, order, "highpass", "LR"
    )
    expected = 10.0 ** (-6.020599913279624 / 20.0)
    assert target_lp[0] == pytest.approx(0.5, abs=1e-12)
    assert target_hp[0] == pytest.approx(0.5, abs=1e-12)
    assert 20.0 * np.log10(target_lp[0]) == pytest.approx(-6.0205999133, abs=1e-9)
    assert expected == pytest.approx(0.5, abs=1e-12)


def test_linkwitz_riley_lowpass_and_highpass_are_amplitude_complements() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 500)
    low = acoustic_crossover_target(frequencies, 1_000.0, 6, "lowpass", "LR")
    high = acoustic_crossover_target(frequencies, 1_000.0, 6, "highpass", "LR")
    np.testing.assert_allclose(low + high, np.ones_like(frequencies), rtol=1e-12, atol=1e-12)


def test_acoustic_target_remains_finite_for_extreme_frequency_ratio() -> None:
    target = acoustic_crossover_target(
        np.array([1e-200, 1e200]), 1e-200, 8, "lowpass", "LR"
    )
    assert np.all(np.isfinite(target))


@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_linkwitz_riley_iir_sections_match_ideal_target(order: int) -> None:
    frequencies = np.geomspace(100.0, 18_000.0, 600)
    sections = _design_lr_sections(48_000.0, 1_000.0, order, "lowpass")
    actual_db = magnitude_db(frequency_response(sections, frequencies, 48_000.0))
    target_db = 20.0 * np.log10(
        acoustic_crossover_target(
            frequencies, 1_000.0, order, "lowpass", "LR", sample_rate_hz=48_000.0
        )
    )
    # Match the response evaluator's documented -160 dB numerical floor.
    np.testing.assert_allclose(
        actual_db, np.maximum(target_db, -160.0), atol=1e-8, rtol=0.0
    )


@pytest.mark.parametrize("slope", [24.0, np.float64(24.0), True])
def test_electrical_crossover_rejects_non_integer_slope(slope) -> None:
    with pytest.raises(TypeError, match="slope must be an integer"):
        design_electrical_crossover(
            48_000,
            1_000.0,
            filter_type="low_pass",
            alignment="butterworth",
            slope_db_oct=slope,
        )


def test_electrical_crossover_rejects_unsupported_integer_slope() -> None:
    with pytest.raises(ValueError, match="Unsupported electrical crossover slope"):
        design_electrical_crossover(
            48_000,
            1_000.0,
            filter_type="low_pass",
            alignment="butterworth",
            slope_db_oct=10,
        )


def test_single_edge_synthesis_rejects_fractional_order() -> None:
    frequencies = np.geomspace(100.0, 18_000.0, 100)
    with pytest.raises(TypeError, match="integer"):
        synthesize_acoustic_crossover(
            frequencies, np.zeros_like(frequencies), 48_000, 1_000.0,
            acoustic_order=4.5,
        )


def test_single_edge_solution_trace_arrays_are_immutable() -> None:
    frequencies = np.geomspace(100.0, 18_000.0, 200)
    measured = np.zeros_like(frequencies)
    result = synthesize_acoustic_crossover(
        frequencies,
        measured,
        48_000,
        1_000.0,
        4,
        alignment="highpass",
        reference_band_hz=(3_000.0, 8_000.0),
    )

    for values in (result.frequencies_hz, result.target_db, result.predicted_db):
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values[0] = 0.0


def test_bandpass_solution_trace_arrays_are_immutable() -> None:
    sample_rate = 48_000
    frequencies = np.geomspace(100.0, 18_000.0, 300)
    source = (
        high_pass(sample_rate, 500.0),
        high_pass(sample_rate, 500.0),
        low_pass(sample_rate, 4_000.0),
        low_pass(sample_rate, 4_000.0),
    )
    measured = magnitude_db(frequency_response(source, frequencies, sample_rate))
    result = synthesize_acoustic_bandpass(
        frequencies,
        measured,
        sample_rate,
        500.0,
        4,
        4_000.0,
        4,
        reference_band_hz=(1_000.0, 2_500.0),
    )

    for values in (result.frequencies_hz, result.target_db, result.predicted_db):
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values[0] = 0.0

