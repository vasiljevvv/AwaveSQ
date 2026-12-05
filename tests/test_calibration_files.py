import numpy as np
import pytest

from awavesq.core.calibration import CalibrationCurve
from awavesq.infrastructure.calibration_files import load_calibration


def test_calibration_curve_uses_log_frequency_interpolation_and_no_extrapolation() -> None:
    curve = CalibrationCurve(
        np.array([100.0, 1_000.0, 10_000.0]),
        np.array([-1.0, 0.0, 2.0]),
    )
    result = curve.correction_at(np.array([10.0, 100.0, np.sqrt(10_000_000.0), 10_000.0, 20_000.0]))
    assert np.isnan(result[[0, 4]]).all()
    np.testing.assert_allclose(result[1:4], [-1.0, 1.0, 2.0])
    valid = curve.valid_mask_at(
        np.array([10.0, 100.0, np.sqrt(10_000_000.0), 10_000.0, 20_000.0])
    )
    np.testing.assert_array_equal(valid, [False, True, True, True, False])


def test_calibration_rejects_unsorted_or_duplicate_frequencies() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        CalibrationCurve(np.array([100.0, 100.0, 1000.0]), np.zeros(3))


def test_calibration_arrays_are_defensively_copied_and_read_only() -> None:
    frequencies = np.array([20.0, 100.0, 1000.0])
    corrections = np.array([0.0, 1.0, 2.0])
    curve = CalibrationCurve(frequencies, corrections)
    frequencies[0] = 999.0
    assert curve.frequencies_hz[0] == 20.0
    with pytest.raises(ValueError):
        curve.correction_db[0] = 10.0


def test_load_decimal_comma_semicolon_calibration(tmp_path) -> None:
    path = tmp_path / "mic.txt"
    path.write_text("# Frequency;Correction\n20,0; -1,5\n100,0; 0,0\n1000,0; 2,0\n", encoding="utf-8")
    curve = load_calibration(path)
    np.testing.assert_allclose(curve.frequencies_hz, [20, 100, 1000])
    np.testing.assert_allclose(curve.correction_db, [-1.5, 0.0, 2.0])


def test_load_calibration_keeps_last_duplicate_frequency(tmp_path) -> None:
    path = tmp_path / "mic.txt"
    path.write_text("20 -1\n100 0\n100 1\n1000 2\n", encoding="utf-8")
    curve = load_calibration(path)
    np.testing.assert_allclose(curve.frequencies_hz, [20, 100, 1000])
    np.testing.assert_allclose(curve.correction_db, [-1, 1, 2])


def test_load_comma_delimited_csv_with_decimal_points(tmp_path) -> None:
    path = tmp_path / "mic.csv"
    path.write_text("Frequency,Correction\n20.0,-1.5\n100.0,0.0\n1000.0,2.0\n", encoding="utf-8")
    curve = load_calibration(path)
    np.testing.assert_allclose(curve.frequencies_hz, [20, 100, 1000])
    np.testing.assert_allclose(curve.correction_db, [-1.5, 0.0, 2.0])


def test_load_rejects_ambiguous_comma_decimal_csv(tmp_path) -> None:
    path = tmp_path / "mic.csv"
    path.write_text("20,0,-1,5\n100,0,0,0\n1000,0,2,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous comma-delimited"):
        load_calibration(path)


def test_load_rejects_malformed_numeric_correction_instead_of_shifting_columns(tmp_path) -> None:
    path = tmp_path / "mic.txt"
    path.write_text("20 -1\n100\n1000 2\n", encoding="utf-8")
    curve = load_calibration(path)
    np.testing.assert_allclose(curve.frequencies_hz, [20, 1000])
    np.testing.assert_allclose(curve.correction_db, [-1, 2])
