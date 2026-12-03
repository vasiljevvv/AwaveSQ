import numpy as np
import pytest

from awavesq.core.filters import (
    Biquad,
    all_pass,
    frequency_response,
    high_pass,
    high_shelf,
    low_pass,
    low_shelf,
    magnitude_db,
    peaking_eq,
)


def test_peaking_eq_has_requested_gain_at_center_frequency() -> None:
    sample_rate = 48_000
    center = 1_000.0
    section = peaking_eq(sample_rate, center, 6.0, 1.0)
    response = frequency_response([section], np.array([center]), sample_rate)
    assert abs(float(magnitude_db(response)[0]) - 6.0) < 1e-10


def test_zero_gain_peaking_eq_is_flat() -> None:
    section = peaking_eq(48_000, 1_000, 0.0, 1.2)
    frequencies = np.geomspace(20, 20_000, 500)
    response = frequency_response([section], frequencies, 48_000)
    np.testing.assert_allclose(np.abs(response), 1.0, atol=1e-12)


def test_butterworth_lowpass_and_highpass_are_minus_three_db_at_cutoff() -> None:
    cutoff = 1_000.0
    frequencies = np.array([cutoff])
    lp = frequency_response([low_pass(48_000, cutoff)], frequencies, 48_000)
    hp = frequency_response([high_pass(48_000, cutoff)], frequencies, 48_000)
    expected = 20.0 * np.log10(1.0 / np.sqrt(2.0))
    assert abs(float(magnitude_db(lp)[0]) - expected) < 1e-10
    assert abs(float(magnitude_db(hp)[0]) - expected) < 1e-10


def test_cascade_response_multiplies_sections() -> None:
    frequencies = np.geomspace(20, 20_000, 200)
    first = peaking_eq(48_000, 500, 3.0, 1.0)
    second = peaking_eq(48_000, 3_000, -4.0, 1.5)
    combined = frequency_response([first, second], frequencies, 48_000)
    separate = (
        frequency_response([first], frequencies, 48_000)
        * frequency_response([second], frequencies, 48_000)
    )
    np.testing.assert_allclose(combined, separate, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("frequency", [0, -1, 24_000, 30_000])
def test_filter_design_rejects_frequency_outside_nyquist(frequency: float) -> None:
    with pytest.raises(ValueError):
        peaking_eq(48_000, frequency, 3.0, 1.0)


def test_biquad_rejects_non_finite_coefficients() -> None:
    with pytest.raises(ValueError):
        Biquad(float("nan"), 0.0, 0.0, 0.0, 0.0)


def test_response_rejects_frequency_above_nyquist() -> None:
    with pytest.raises(ValueError, match="Nyquist"):
        frequency_response([], np.array([25_000.0]), 48_000)


def test_biquad_rejects_unstable_poles() -> None:
    with pytest.raises(ValueError, match="not stable"):
        Biquad(1.0, 0.0, 0.0, -2.0, 1.0)



@pytest.mark.parametrize("value", [True, "48000", float("nan"), float("inf")])
def test_filter_design_rejects_non_numeric_or_non_finite_sample_rate(value) -> None:
    with pytest.raises((TypeError, ValueError)):
        peaking_eq(value, 1_000.0, 3.0, 1.0)


def test_frequency_response_rejects_non_finite_frequency_axis() -> None:
    with pytest.raises(ValueError, match="finite"):
        frequency_response([], np.array([100.0, np.nan]), 48_000)


def test_frequency_response_rejects_text_frequency_axis() -> None:
    with pytest.raises(TypeError, match="numeric"):
        frequency_response([], np.array(["100", "1000"]), 48_000)


def test_magnitude_db_rejects_non_finite_complex_response() -> None:
    with pytest.raises(ValueError, match="finite"):
        magnitude_db(np.array([1.0 + 0.0j, complex(float("nan"), 0.0)]))


@pytest.mark.parametrize("coefficients", [
    (True, 0.0, 0.0, 0.0, 0.0),
    ("1.0", 0.0, 0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, float("inf"), 0.0),
])
def test_biquad_rejects_boolean_text_and_non_finite_coefficients(coefficients) -> None:
    with pytest.raises((TypeError, ValueError)):
        Biquad(*coefficients)


def test_magnitude_db_rejects_floor_below_float64_safe_range() -> None:
    with pytest.raises(ValueError, match="supported range"):
        magnitude_db(np.array([0.0 + 0.0j]), floor_db=-10_000.0)


def test_low_shelf_reaches_requested_low_frequency_gain() -> None:
    section = low_shelf(48_000, 1_000.0, 6.0)
    response = frequency_response([section], np.array([20.0, 20_000.0]), 48_000)
    gains = magnitude_db(response)
    assert gains[0] == pytest.approx(6.0, abs=0.02)
    assert gains[1] == pytest.approx(0.0, abs=0.02)


def test_high_shelf_reaches_requested_high_frequency_gain() -> None:
    section = high_shelf(48_000, 4_000.0, -6.0)
    response = frequency_response([section], np.array([20.0, 20_000.0]), 48_000)
    gains = magnitude_db(response)
    assert gains[0] == pytest.approx(0.0, abs=0.02)
    assert gains[1] == pytest.approx(-6.0, abs=0.02)


@pytest.mark.parametrize("designer", [low_shelf, high_shelf])
def test_zero_gain_shelf_is_flat(designer) -> None:
    section = designer(48_000, 1_000.0, 0.0, slope=0.7)
    frequencies = np.geomspace(20.0, 20_000.0, 500)
    response = frequency_response([section], frequencies, 48_000)
    np.testing.assert_allclose(np.abs(response), 1.0, atol=1e-12)


def test_all_pass_has_unity_magnitude_and_frequency_dependent_phase() -> None:
    section = all_pass(48_000, 1_000.0, q=0.8)
    frequencies = np.geomspace(20.0, 20_000.0, 500)
    response = frequency_response([section], frequencies, 48_000)
    np.testing.assert_allclose(np.abs(response), 1.0, atol=1e-12)
    phase = np.unwrap(np.angle(response))
    assert np.ptp(phase) > np.deg2rad(90.0)


@pytest.mark.parametrize("slope", [0.0, -0.5, 1.01, True, float("nan")])
def test_shelf_rejects_invalid_slope(slope) -> None:
    with pytest.raises((TypeError, ValueError)):
        low_shelf(48_000, 1_000.0, 3.0, slope=slope)
