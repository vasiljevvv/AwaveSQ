import numpy as np
import pytest

from awavesq.application.use_cases.dsp_response import CalculateDspChannelResponse
from awavesq.core.channel_response import (
    apply_channel_controls,
    cascade_group_delay_ms,
    group_delay_ms,
)
from awavesq.core.filters import all_pass, frequency_response, high_shelf, peaking_eq
from awavesq.domain.dsp import (
    DspAllPassBand,
    DspCrossoverFilter,
    DspChannelConfig,
    DspEqBand,
    DspShelfBand,
)


def test_channel_controls_apply_gain_delay_polarity_and_rotation() -> None:
    frequencies = np.array([0.0, 100.0, 1_000.0, 5_000.0])
    response = np.ones(frequencies.size, dtype=np.complex128)
    actual = apply_channel_controls(
        response,
        frequencies,
        sample_rate_hz=48_000,
        preamp_db=6.0,
        delay_ms=1.0,
        polarity_inverted=True,
        phase_rotation_deg=30.0,
    )
    expected = -(10.0 ** (6.0 / 20.0)) * np.exp(
        -2j * np.pi * frequencies * 0.001
    ) * np.exp(1j * np.deg2rad(30.0))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_channel_controls_reject_phase_rotation_off_hardware_grid() -> None:
    with pytest.raises(ValueError, match="6-degree"):
        apply_channel_controls(
            np.ones(3), np.array([100.0, 200.0, 300.0]),
            sample_rate_hz=48_000, phase_rotation_deg=5.999,
        )


def test_group_delay_recovers_known_pure_delay() -> None:
    frequencies = np.linspace(20.0, 20_000.0, 4096)
    delay_seconds = 0.0025
    response = np.exp(-2j * np.pi * frequencies * delay_seconds)
    actual = group_delay_ms(response, frequencies)
    np.testing.assert_allclose(actual[2:-2], delay_seconds * 1000.0, atol=1e-9)


def test_group_delay_rejects_non_monotonic_axis_and_response_zeros() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        group_delay_ms(np.ones(3), np.array([100.0, 300.0, 200.0]))
    with pytest.raises(ValueError, match="zeros"):
        group_delay_ms(np.array([1.0, 0.0, 1.0]), np.array([100.0, 200.0, 300.0]))


def test_calculate_channel_response_combines_all_supported_iir_filters() -> None:
    channel = DspChannelConfig(
        channel_id="front_left",
        preamp_db=-2.0,
        delay_ms=1.25,
        polarity_inverted=True,
        eq_bands=(DspEqBand(1_000.0, -3.0, 1.1),),
        shelf_bands=(
            DspShelfBand("low_shelf", 100.0, 2.0),
            DspShelfBand("high_shelf", 10_000.0, 1.5),
        ),
        all_pass_bands=(DspAllPassBand(700.0, 0.8),),
        phase_rotation_deg=24.0,
    )
    frequencies = np.geomspace(20.0, 20_000.0, 2048)
    result = CalculateDspChannelResponse().execute(channel, frequencies, 48_000)
    assert result.complex_response.shape == frequencies.shape
    assert result.magnitude_db.shape == frequencies.shape
    assert result.phase_rad.shape == frequencies.shape
    assert result.group_delay_ms.shape == frequencies.shape
    assert np.all(np.isfinite(result.complex_response))
    assert np.all(np.isfinite(result.group_delay_ms))
    np.testing.assert_array_equal(result.frequencies_hz, frequencies)


def test_all_pass_changes_phase_without_changing_magnitude() -> None:
    plain = DspChannelConfig(channel_id="plain")
    with_allpass = DspChannelConfig(
        channel_id="ap", all_pass_bands=(DspAllPassBand(1_000.0, 0.7),)
    )
    frequencies = np.geomspace(20.0, 20_000.0, 2048)
    use_case = CalculateDspChannelResponse()
    base = use_case.execute(plain, frequencies, 48_000)
    changed = use_case.execute(with_allpass, frequencies, 48_000)
    np.testing.assert_allclose(changed.magnitude_db, base.magnitude_db, atol=1e-10)
    assert np.max(np.abs(changed.phase_rad - base.phase_rad)) > 0.1


@pytest.mark.parametrize(
    ("frequencies", "sample_rate"),
    [
        (np.array([100.0, 200.0, 150.0]), 48_000),
        (np.array([100.0, 200.0, 30_000.0]), 48_000),
        (np.array([100.0, np.nan, 300.0]), 48_000),
    ],
)
def test_calculate_channel_response_rejects_invalid_frequency_axis(
    frequencies: np.ndarray, sample_rate: int
) -> None:
    with pytest.raises(ValueError):
        CalculateDspChannelResponse().execute(
            DspChannelConfig(channel_id="left"), frequencies, sample_rate
        )


@pytest.mark.parametrize(
    "frequencies",
    [
        np.array([True, False, True]),
        np.array(["100", "200", "300"]),
    ],
)
def test_calculate_channel_response_rejects_coerced_frequency_dtypes(
    frequencies: np.ndarray,
) -> None:
    with pytest.raises(TypeError, match="real numeric"):
        CalculateDspChannelResponse().execute(
            DspChannelConfig(channel_id="left"), frequencies, 48_000
        )


def test_calculated_channel_response_arrays_are_immutable() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 256)
    result = CalculateDspChannelResponse().execute(
        DspChannelConfig(channel_id="front_left"), frequencies, 48_000
    )
    with pytest.raises(ValueError):
        result.magnitude_db[0] = 1.0
    with pytest.raises(ValueError):
        result.complex_response[0] = 0.0


def test_analytic_group_delay_recovers_15ms_on_log_frequency_grid() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 2048)
    actual = cascade_group_delay_ms(
        (), frequencies, 48_000, delay_ms=15.0
    )
    np.testing.assert_allclose(actual, 15.0, atol=1e-12)


def test_calculated_channel_group_delay_is_not_phase_unwrap_limited() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 2048)
    result = CalculateDspChannelResponse().execute(
        DspChannelConfig(channel_id="front_left", delay_ms=15.0),
        frequencies,
        48_000,
    )
    np.testing.assert_allclose(result.group_delay_ms, 15.0, atol=1e-12)
    # Returned phase is intentionally wrapped; it must not pretend to be a
    # correctly unwrapped phase on a grid too sparse for a 15 ms delay.
    np.testing.assert_allclose(
        result.phase_rad, np.angle(result.complex_response), atol=1e-12
    )


def test_analytic_cascade_group_delay_matches_dense_phase_derivative() -> None:
    sample_rate = 48_000
    sections = (
        peaking_eq(sample_rate, 1_000.0, 5.0, 2.0),
        all_pass(sample_rate, 2_200.0, 1.3),
        high_shelf(sample_rate, 8_000.0, 2.0, 0.8),
    )
    frequencies = np.linspace(20.0, 20_000.0, 20_001)
    response = frequency_response(sections, frequencies, sample_rate)
    numerical = group_delay_ms(response, frequencies)
    analytic = cascade_group_delay_ms(
        sections, frequencies, sample_rate, delay_ms=3.25
    )
    np.testing.assert_allclose(
        analytic[2:-2], numerical[2:-2] + 3.25, atol=2e-5
    )


@pytest.mark.parametrize("sample_rate", [44_100, 48_000, 96_000])
def test_analytic_group_delay_matches_numerical_derivative_for_each_iir_type(
    sample_rate: int,
) -> None:
    from awavesq.core.filters import high_pass, low_pass, low_shelf

    sections_by_type = (
        (peaking_eq(sample_rate, 1_000.0, 8.0, 1.4),),
        (low_pass(sample_rate, 4_000.0, q=0.8),),
        (high_pass(sample_rate, 180.0, q=0.9),),
        (low_shelf(sample_rate, 220.0, -5.0, slope=0.7),),
        (high_shelf(sample_rate, 7_000.0, 4.0, slope=0.65),),
        (all_pass(sample_rate, 2_200.0, q=1.3),),
        (
            peaking_eq(sample_rate, 900.0, -12.0, 3.0),
            all_pass(sample_rate, 3_100.0, q=0.65),
            low_shelf(sample_rate, 140.0, 3.0, slope=0.8),
            high_shelf(sample_rate, 9_000.0, -2.0, slope=0.9),
        ),
    )
    frequencies = np.linspace(20.0, sample_rate * 0.44, 40_001)
    for sections in sections_by_type:
        response = frequency_response(sections, frequencies, sample_rate)
        numerical = group_delay_ms(response, frequencies)
        analytic = cascade_group_delay_ms(sections, frequencies, sample_rate)
        np.testing.assert_allclose(
            analytic[2:-2], numerical[2:-2], atol=1.5e-4, rtol=2e-5
        )


def test_constant_phase_rotation_and_polarity_do_not_change_group_delay() -> None:
    frequencies = np.linspace(100.0, 5_000.0, 9_801)
    base = np.exp(-2j * np.pi * frequencies * 0.00035)
    changed = apply_channel_controls(
        np.ones(frequencies.size, dtype=np.complex128),
        frequencies,
        sample_rate_hz=48_000,
        delay_ms=0.35,
        polarity_inverted=True,
        phase_rotation_deg=174.0,
    )
    base_delay = group_delay_ms(base, frequencies)
    changed_delay = group_delay_ms(changed, frequencies)
    np.testing.assert_allclose(base_delay[2:-2], 0.35, atol=1e-10)
    np.testing.assert_allclose(changed_delay[2:-2], base_delay[2:-2], atol=1e-10)


def test_all_pass_analytic_group_delay_is_positive_and_matches_phase_derivative() -> None:
    sample_rate = 48_000
    section = all_pass(sample_rate, 1_500.0, q=0.7)
    frequencies = np.linspace(100.0, 8_000.0, 31_601)
    response = frequency_response([section], frequencies, sample_rate)
    numerical = group_delay_ms(response, frequencies)
    analytic = cascade_group_delay_ms([section], frequencies, sample_rate)
    np.testing.assert_allclose(analytic[2:-2], numerical[2:-2], atol=2e-6)
    assert np.max(analytic) > 0.0



@pytest.mark.parametrize("delay_ms", [-0.001, 15.000001, 100.0])
def test_channel_transfer_controls_enforce_a10d_delay_ceiling(delay_ms: float) -> None:
    with pytest.raises(ValueError, match="0..15 ms"):
        apply_channel_controls(
            np.ones(3, dtype=np.complex128),
            np.array([100.0, 200.0, 300.0]),
            sample_rate_hz=48_000,
            delay_ms=delay_ms,
        )


@pytest.mark.parametrize("delay_ms", [-0.001, 15.000001, 100.0])
def test_analytic_group_delay_enforces_a10d_delay_ceiling(delay_ms: float) -> None:
    with pytest.raises(ValueError, match="0..15 ms"):
        cascade_group_delay_ms(
            (), np.array([100.0, 200.0, 300.0]), 48_000, delay_ms=delay_ms
        )



@pytest.mark.parametrize(
    ("family", "slope", "expected_db"),
    [
        ("linkwitz_riley", 12, -6.020599913),
        ("linkwitz_riley", 24, -6.020599913),
        ("linkwitz_riley", 36, -6.020599913),
        ("linkwitz_riley", 48, -6.020599913),
        ("butterworth", 6, -3.010299957),
        ("butterworth", 24, -3.010299957),
        ("bessel", 12, -3.010299957),
        ("bessel", 48, -3.010299957),
    ],
)
def test_channel_crossover_design_has_expected_cutoff_magnitude(
    family: str, slope: int, expected_db: float
) -> None:
    channel = DspChannelConfig(
        channel_id="crossover",
        high_pass=DspCrossoverFilter(
            "high_pass", 1_000.0, family, slope
        ),
    )
    result = CalculateDspChannelResponse().execute(
        channel, np.array([100.0, 1_000.0, 10_000.0]), 48_000
    )
    assert result.magnitude_db[1] == pytest.approx(expected_db, abs=0.03)
    assert np.all(np.isfinite(result.group_delay_ms))


@pytest.mark.parametrize("slope", [6, 12, 18, 24, 30, 36, 42, 48])
@pytest.mark.parametrize("family", ["butterworth", "bessel"])
def test_butterworth_and_bessel_crossover_orders_are_stable(
    family: str, slope: int
) -> None:
    channel = DspChannelConfig(
        channel_id="wide_range",
        high_pass=DspCrossoverFilter("high_pass", 120.0, family, slope),
        low_pass=DspCrossoverFilter("low_pass", 8_000.0, family, slope),
    )
    frequencies = np.geomspace(20.0, 20_000.0, 2_048)
    result = CalculateDspChannelResponse().execute(channel, frequencies, 48_000)
    assert np.all(np.isfinite(result.complex_response))
    assert np.all(np.isfinite(result.group_delay_ms))


def test_linkwitz_riley_rejects_odd_order_slopes() -> None:
    with pytest.raises(ValueError, match="even order"):
        DspCrossoverFilter("high_pass", 100.0, "linkwitz_riley", 18)


def test_bandpass_crossover_rejects_reversed_edges() -> None:
    with pytest.raises(ValueError, match="HPF frequency below LPF"):
        DspChannelConfig(
            channel_id="invalid_band",
            high_pass=DspCrossoverFilter("high_pass", 500.0),
            low_pass=DspCrossoverFilter("low_pass", 400.0),
        )


def test_channel_response_combines_bpf_edges_with_eq_and_delay() -> None:
    channel = DspChannelConfig(
        channel_id="midbass",
        high_pass=DspCrossoverFilter("high_pass", 70.0, "linkwitz_riley", 24),
        low_pass=DspCrossoverFilter("low_pass", 400.0, "linkwitz_riley", 24),
        eq_bands=(DspEqBand(180.0, -2.0, 1.0),),
        delay_ms=2.0,
    )
    frequencies = np.geomspace(20.0, 2_000.0, 2_048)
    result = CalculateDspChannelResponse().execute(channel, frequencies, 48_000)
    assert result.magnitude_db[0] < -20.0
    assert result.magnitude_db[-1] < -20.0
    assert np.all(np.isfinite(result.complex_response))
    assert np.all(np.isfinite(result.group_delay_ms))
