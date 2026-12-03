import numpy as np

from awavesq.core.calibration import CalibrationCurve


def test_calibration_interpolates_in_log_frequency_and_does_not_extrapolate() -> None:
    curve = CalibrationCurve(
        frequencies_hz=np.array([100.0, 1_000.0, 10_000.0]),
        correction_db=np.array([0.0, 10.0, 20.0]),
    )
    actual = curve.correction_at(np.array([10.0, 100.0, 1_000.0, 10_000.0, 20_000.0]))
    np.testing.assert_allclose(actual, [0.0, 0.0, 10.0, 20.0, 0.0])


def test_calibration_returns_zero_for_non_positive_frequencies() -> None:
    curve = CalibrationCurve(
        frequencies_hz=np.array([100.0, 1_000.0, 10_000.0]),
        correction_db=np.array([1.0, 2.0, 3.0]),
    )
    actual = curve.correction_at(np.array([-1.0, 0.0, 100.0]))
    np.testing.assert_allclose(actual, [0.0, 0.0, 1.0])
