import numpy as np

from awavesq.core.calibration import CalibrationCurve


def test_calibration_interpolates_in_log_frequency_and_does_not_extrapolate() -> None:
    curve = CalibrationCurve(
        frequencies_hz=np.array([100.0, 1_000.0, 10_000.0]),
        correction_db=np.array([0.0, 10.0, 20.0]),
    )
    actual = curve.correction_at(np.array([10.0, 100.0, 1_000.0, 10_000.0, 20_000.0]))
    np.testing.assert_allclose(
        actual, [np.nan, 0.0, 10.0, 20.0, np.nan], equal_nan=True
    )
    np.testing.assert_array_equal(
        curve.valid_mask_at(np.array([10.0, 100.0, 1_000.0, 10_000.0, 20_000.0])),
        [False, True, True, True, False],
    )


def test_calibration_marks_non_positive_frequencies_invalid() -> None:
    curve = CalibrationCurve(
        frequencies_hz=np.array([100.0, 1_000.0, 10_000.0]),
        correction_db=np.array([1.0, 2.0, 3.0]),
    )
    actual = curve.correction_at(np.array([-1.0, 0.0, 100.0]))
    np.testing.assert_allclose(actual, [np.nan, np.nan, 1.0], equal_nan=True)
    np.testing.assert_array_equal(
        curve.valid_mask_at(np.array([-1.0, 0.0, 100.0])),
        [False, False, True],
    )
