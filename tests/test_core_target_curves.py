import numpy as np
import pytest

from awavesq.core.target_curves import TargetCurve, interpolate_target


def test_target_interpolation_is_linear_in_log_frequency() -> None:
    target = TargetCurve(
        np.array([100.0, 1_000.0, 10_000.0]),
        np.array([0.0, 6.0, 12.0]),
        "test",
    )
    actual = interpolate_target(target, np.array([100.0, np.sqrt(10_000_000.0), 10_000.0]))
    np.testing.assert_allclose(actual, [0.0, 9.0, 12.0])


def test_target_interpolation_rejects_extrapolation_by_default() -> None:
    target = TargetCurve(np.array([100.0, 1_000.0]), np.array([0.0, 3.0]))
    with pytest.raises(ValueError, match="outside target range"):
        interpolate_target(target, np.array([50.0]))


def test_target_extrapolation_when_explicitly_enabled_is_constant() -> None:
    target = TargetCurve(np.array([100.0, 1_000.0]), np.array([1.0, 4.0]))
    actual = interpolate_target(target, np.array([50.0, 2_000.0]), allow_extrapolation=True)
    np.testing.assert_allclose(actual, [1.0, 4.0])


def test_target_curve_rejects_unsorted_frequency_axis() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        TargetCurve(np.array([1_000.0, 100.0]), np.array([0.0, 1.0]))
