import numpy as np

from awavesq.application.use_cases.sweep import apply_microphone_calibration
from awavesq.core.calibration import CalibrationCurve
from awavesq.core.sweep import SweepAnalysis, TimingMarkers


def test_sweep_calibration_corrects_magnitude_only_and_masks_out_of_range_bins() -> None:
    frequencies = np.array([10.0, 100.0, 1_000.0, 10_000.0, 20_000.0])
    phase = np.linspace(-1.0, 1.0, frequencies.size)
    analysis = SweepAnalysis(
        frequencies_hz=frequencies,
        magnitude_db=np.full(frequencies.size, -20.0),
        phase_rad=phase,
        group_delay_ms=np.zeros(frequencies.size),
        impulse_response=np.zeros(128),
        impulse_time_seconds=np.arange(128) / 48_000,
        arrival_delay_ms=0.0,
        clock_drift_ppm=0.0,
        timing_markers=TimingMarkers(0, 100, 100, 100, 0.0, 1.0, 1.0),
        timing_reference_id="right_cdt",
        timing_session_id="session-1",
    )
    calibration = CalibrationCurve(
        np.array([100.0, 1_000.0, 10_000.0]),
        np.array([1.0, 2.0, 3.0]),
        source="em01_0deg.txt",
    )

    calibrated = apply_microphone_calibration(analysis, calibration)

    np.testing.assert_array_equal(
        calibrated.magnitude_valid_mask,
        [False, True, True, True, False],
    )
    assert np.isnan(calibrated.magnitude_db[[0, 4]]).all()
    np.testing.assert_allclose(calibrated.magnitude_db[1:4], [-19.0, -18.0, -17.0])
    np.testing.assert_array_equal(calibrated.phase_rad, phase)
    assert calibrated.calibration_source == "em01_0deg.txt"
    assert calibrated.magnitude_valid_mask is not None
    assert not calibrated.magnitude_valid_mask.flags.writeable



def test_sweep_calibration_preserves_preexisting_invalid_magnitude_bins() -> None:
    from dataclasses import replace

    frequencies = np.array([100.0, 1_000.0, 10_000.0])
    analysis = SweepAnalysis(
        frequencies_hz=frequencies,
        magnitude_db=np.array([-20.0, -21.0, -22.0]),
        phase_rad=np.zeros(3),
        group_delay_ms=np.zeros(3),
        impulse_response=np.zeros(16),
        impulse_time_seconds=np.arange(16) / 48_000,
        arrival_delay_ms=0.0,
        clock_drift_ppm=0.0,
        timing_markers=TimingMarkers(0, 100, 100, 100, 0.0, 1.0, 1.0),
        magnitude_valid_mask=np.array([True, False, True]),
    )
    calibration = CalibrationCurve(
        frequencies, np.array([1.0, 2.0, 3.0]), source="test-calibration"
    )

    calibrated = apply_microphone_calibration(analysis, calibration)

    np.testing.assert_array_equal(calibrated.magnitude_valid_mask, [True, False, True])
    assert np.isnan(calibrated.magnitude_db[1])
    np.testing.assert_allclose(calibrated.magnitude_db[[0, 2]], [-19.0, -19.0])
