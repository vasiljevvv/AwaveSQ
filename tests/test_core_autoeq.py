from dataclasses import replace

import numpy as np
import pytest

from awavesq.core.autoeq import design_auto_eq
from awavesq.core.filters import frequency_response, magnitude_db, peaking_eq
from awavesq.core.target_curves import TargetCurve, interpolate_target
from awavesq.domain.autoeq import AutoEqSettings


def _flat_target(low: float = 20.0, high: float = 20_000.0) -> TargetCurve:
    return TargetCurve(np.geomspace(low, high, 300), np.zeros(300), "Flat")


def test_autoeq_reduces_a_synthetic_peaking_error() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 800)
    defect = peaking_eq(48_000, 1_000.0, 5.0, 1.2)
    measured = magnitude_db(frequency_response([defect], frequencies, 48_000))
    settings = AutoEqSettings(
        frequency_min_hz=100.0,
        frequency_max_hz=10_000.0,
        max_filters=3,
        smoothing_octaves=0.0,
        max_nfev=160,
    )
    result = design_auto_eq(frequencies, measured, _flat_target(), settings)
    assert result.filters
    assert result.final_rms_error_db < result.initial_rms_error_db * 0.25
    assert result.filters[0].gain_db < 0.0
    assert all(0.5 <= item.q <= 8.0 for item in result.filters)
    assert result.peak_boost_db >= 0.0
    assert result.recommended_preamp_db == -result.peak_boost_db


def test_autoeq_flat_response_needs_no_filters() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 400)
    result = design_auto_eq(frequencies, np.zeros(400), _flat_target())
    assert result.filters == ()
    assert result.initial_rms_error_db < 1e-10
    assert result.final_rms_error_db < 1e-10
    assert result.converged
    assert result.peak_boost_db == 0.0
    assert result.recommended_preamp_db == 0.0


def test_autoeq_never_exceeds_configured_boost_and_filter_count() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 500)
    defect = peaking_eq(48_000, 1_000.0, -12.0, 1.0)
    measured = magnitude_db(frequency_response([defect], frequencies, 48_000))
    settings = AutoEqSettings(
        frequency_min_hz=100.0,
        frequency_max_hz=10_000.0,
        max_filters=2,
        max_boost_db=2.0,
        smoothing_octaves=0.0,
        max_nfev=100,
    )
    result = design_auto_eq(frequencies, measured, _flat_target(), settings)
    assert len(result.filters) <= 2
    assert all(item.gain_db <= 2.0 + 1e-8 for item in result.filters)
    assert all(item.gain_db >= -12.0 - 1e-8 for item in result.filters)


def test_autoeq_rejects_target_extrapolation() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 300)
    target = _flat_target(100.0, 10_000.0)
    with pytest.raises(ValueError, match="outside target range"):
        design_auto_eq(frequencies, np.zeros(300), target)


def test_autoeq_rejects_non_monotonic_frequency_axis() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 300)
    frequencies[100] = frequencies[99]
    with pytest.raises(ValueError, match="strictly increasing"):
        design_auto_eq(frequencies, np.zeros(300), _flat_target())


def test_autoeq_result_arrays_are_read_only() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 300)
    result = design_auto_eq(frequencies, np.zeros(300), _flat_target())
    with pytest.raises(ValueError):
        result.corrected_db[0] = 5.0


def test_autoeq_result_rejects_mismatched_trace_lengths() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 300)
    result = design_auto_eq(frequencies, np.zeros(300), _flat_target())
    with pytest.raises(ValueError, match="paired one-dimensional"):
        replace(result, corrected_db=result.corrected_db[:-1])


def test_autoeq_result_rejects_non_one_dimensional_trace() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 300)
    result = design_auto_eq(frequencies, np.zeros(300), _flat_target())
    with pytest.raises(ValueError, match="paired one-dimensional"):
        replace(result, residual_db=result.residual_db.reshape(2, -1))


def test_autoeq_result_rejects_non_boolean_validity_mask() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 300)
    result = design_auto_eq(frequencies, np.zeros(300), _flat_target())
    with pytest.raises(TypeError, match="contain booleans"):
        replace(result, valid_mask=np.ones(result.frequencies_hz.size, dtype=float))


def test_autoeq_result_rejects_non_boolean_cancellation_mask() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 300)
    result = design_auto_eq(frequencies, np.zeros(300), _flat_target())
    with pytest.raises(TypeError, match="cancellation mask must contain booleans"):
        replace(result, cancellation_mask=np.zeros(result.frequencies_hz.size, dtype=float))



def test_autoeq_headroom_covers_dense_filter_cascade_peak() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 500)
    defect = peaking_eq(48_000, 1_003.7, -10.0, 2.4)
    measured = magnitude_db(frequency_response([defect], frequencies, 48_000))
    settings = AutoEqSettings(
        frequency_min_hz=100.0,
        frequency_max_hz=10_000.0,
        max_filters=3,
        max_boost_db=3.0,
        smoothing_octaves=0.0,
        max_nfev=160,
    )
    result = design_auto_eq(frequencies, measured, _flat_target(), settings)
    cascade = frequency_response(
        tuple(item.coefficients for item in result.filters),
        np.unique(np.concatenate((
            np.geomspace(100.0, 10_000.0, 65_536),
            np.asarray([item.frequency_hz for item in result.filters]),
        ))),
        48_000,
    )
    actual_peak = max(0.0, float(np.max(magnitude_db(cascade))))
    assert result.peak_boost_db + 1e-8 >= actual_peak
    assert result.recommended_preamp_db <= -actual_peak



@pytest.mark.parametrize("field", [
    "frequency_min_hz",
    "frequency_max_hz",
    "max_boost_db",
    "max_cut_db",
    "q_min",
    "q_max",
    "smoothing_octaves",
    "min_improvement_db",
    "stop_error_db",
    "min_filter_spacing_octaves",
])
def test_autoeq_settings_reject_boolean_numeric_fields(field: str) -> None:
    with pytest.raises(TypeError, match="real numbers"):
        AutoEqSettings(**{field: True})


def test_autoeq_rejects_boolean_custom_config_values() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 300)

    class BooleanBoostConfig:
        sample_rate_hz = 48_000
        frequency_min_hz = 100.0
        frequency_max_hz = 10_000.0
        max_filters = 3
        max_boost_db = True
        max_cut_db = 12.0
        q_min = 0.5
        q_max = 8.0
        smoothing_octaves = 0.0
        min_improvement_db = 0.02
        stop_error_db = 0.5
        min_filter_spacing_octaves = 1.0 / 12.0
        max_nfev = 120

    with pytest.raises(TypeError, match="real numeric"):
        design_auto_eq(frequencies, np.zeros(300), _flat_target(), BooleanBoostConfig())


def test_autoeq_excludes_invalid_frequency_regions_from_fit() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 800)
    defect = peaking_eq(48_000, 1_000.0, 5.0, 1.2)
    measured = magnitude_db(frequency_response([defect], frequencies, 48_000))
    valid = np.ones(frequencies.size, dtype=bool)
    valid[(frequencies >= 700.0) & (frequencies <= 1_300.0)] = False
    measured[~valid] = np.nan  # Invalid values must not steer the optimizer.
    result = design_auto_eq(
        frequencies, measured, _flat_target(),
        AutoEqSettings(
            frequency_min_hz=100.0,
            frequency_max_hz=10_000.0,
            max_filters=3,
            smoothing_octaves=0.0,
            max_nfev=100,
        ),
        valid_mask=valid,
    )
    assert result.valid_mask is not None
    assert np.count_nonzero(~result.valid_mask) > 0
    assert np.isnan(result.measured_smoothed_db[~result.valid_mask]).all()
    assert np.isnan(result.residual_db[~result.valid_mask]).all()
    assert np.isfinite(result.final_rms_error_db)


def test_autoeq_rejects_insufficient_valid_measurement_points() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 300)
    valid = np.zeros(frequencies.size, dtype=bool)
    valid[:15] = True
    with pytest.raises(ValueError, match="at least 16 valid"):
        design_auto_eq(
            frequencies, np.zeros(300), _flat_target(), valid_mask=valid
        )


def test_autoeq_rejects_non_boolean_validity_mask() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 300)
    with pytest.raises(ValueError, match="boolean array"):
        design_auto_eq(
            frequencies, np.zeros(300), _flat_target(),
            valid_mask=np.ones(300, dtype=float),
        )


def test_autoeq_downweights_low_confidence_measurement_regions() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 800)
    defect = peaking_eq(48_000, 1_000.0, 8.0, 1.0)
    measured = magnitude_db(frequency_response([defect], frequencies, 48_000))
    weights = np.ones(frequencies.size)
    weights[(frequencies >= 300.0) & (frequencies <= 3_000.0)] = 0.001
    result = design_auto_eq(
        frequencies, measured, _flat_target(),
        AutoEqSettings(
            frequency_min_hz=100.0,
            frequency_max_hz=10_000.0,
            max_filters=3,
            smoothing_octaves=0.0,
        ),
        confidence_weights=weights,
    )
    assert result.initial_rms_error_db < 0.5
    assert result.filters == ()
    assert result.confidence_weights is not None
    assert np.any(result.confidence_weights < 1.0)
    with pytest.raises(ValueError):
        result.confidence_weights[0] = 0.0


def test_autoeq_rejects_invalid_confidence_weights() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 300)
    weights = np.ones(300)
    weights[20] = np.nan
    with pytest.raises(ValueError, match="confidence weights"):
        design_auto_eq(
            frequencies, np.zeros(300), _flat_target(),
            confidence_weights=weights,
        )


def test_autoeq_smooths_measurement_without_modifying_target_curve() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 800)
    target_frequencies = np.geomspace(20.0, 20_000.0, 120)
    target_levels = np.zeros(target_frequencies.size)
    target_levels[58:63] = 4.0
    target = TargetCurve(target_frequencies, target_levels, "Intentional narrow feature")
    result = design_auto_eq(
        frequencies,
        np.zeros(frequencies.size),
        target,
        AutoEqSettings(
            frequency_min_hz=100.0,
            frequency_max_hz=10_000.0,
            max_filters=1,
            smoothing_octaves=1.0 / 6.0,
            max_nfev=40,
        ),
    )
    expected = interpolate_target(target, result.frequencies_hz)
    np.testing.assert_allclose(result.target_db, expected, rtol=0.0, atol=1e-12)


def test_autoeq_excludes_narrow_deep_cancellation_from_boost_fitting() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 1_200)
    notch = peaking_eq(48_000, 1_000.0, -18.0, 8.0)
    measured = magnitude_db(frequency_response([notch], frequencies, 48_000))
    result = design_auto_eq(
        frequencies,
        measured,
        _flat_target(),
        AutoEqSettings(
            frequency_min_hz=100.0,
            frequency_max_hz=10_000.0,
            max_filters=8,
            max_boost_db=3.0,
            smoothing_octaves=1.0 / 24.0,
            max_nfev=100,
        ),
    )
    assert result.cancellation_mask is not None
    around_notch = (
        (result.frequencies_hz >= 900.0)
        & (result.frequencies_hz <= 1_100.0)
    )
    assert np.any(result.cancellation_mask & around_notch)
    assert not any(
        item.gain_db > 0.1
        and abs(np.log2(item.frequency_hz / 1_000.0)) < 1.0 / 6.0
        for item in result.filters
    )
    assert result.valid_mask is not None
    assert np.all(result.valid_mask[around_notch])
    assert np.all(np.isfinite(result.corrected_db[around_notch]))


def test_autoeq_does_not_classify_a_broad_response_dip_as_a_narrow_cancellation() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 1_200)
    broad_dip = peaking_eq(48_000, 1_000.0, -10.0, 0.5)
    measured = magnitude_db(frequency_response([broad_dip], frequencies, 48_000))
    result = design_auto_eq(
        frequencies,
        measured,
        _flat_target(),
        AutoEqSettings(
            frequency_min_hz=100.0,
            frequency_max_hz=10_000.0,
            max_filters=3,
            smoothing_octaves=1.0 / 24.0,
            max_nfev=80,
        ),
    )
    assert result.cancellation_mask is not None
    assert not np.any(result.cancellation_mask)
