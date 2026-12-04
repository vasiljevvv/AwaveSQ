import pytest

from awavesq.core.audio_clock import AudioClockDriftEstimator


def test_audio_clock_estimates_positive_adc_clock_drift():
    estimator = AudioClockDriftEstimator(48_000)
    actual_rate = 48_000 * (1.0 + 125e-6)
    for index in range(21):
        frame = round(index * 0.25 * actual_rate)
        timestamp_ns = round(index * 0.25 * 1e9)
        estimator.add_observation(frame, timestamp_ns)
    estimate = estimator.estimate()
    assert estimate.valid
    assert estimate.drift_ppm == pytest.approx(125.0, abs=1.0)
    assert estimate.residual_rms_ms < 0.01


def test_audio_clock_requires_enough_observations_and_duration():
    estimator = AudioClockDriftEstimator(48_000)
    estimator.add_observation(0, 0)
    estimator.add_observation(48_000, 1_000_000_000)
    estimate = estimator.estimate()
    assert not estimate.valid
    assert estimate.observation_count == 2


def test_audio_clock_rejects_non_monotonic_observations():
    estimator = AudioClockDriftEstimator(48_000)
    estimator.add_observation(100, 1_000_000)
    with pytest.raises(ValueError, match="strictly increasing"):
        estimator.add_observation(99, 2_000_000)


def test_audio_clock_invalidates_jittery_timestamps():
    estimator = AudioClockDriftEstimator(48_000, maximum_residual_rms_ms=0.1)
    for index in range(12):
        jitter_ns = 0 if index % 2 == 0 else 2_000_000
        timestamp = index * 250_000_000 + jitter_ns
        frame = index * 12_000
        estimator.add_observation(frame, timestamp)
    assert not estimator.estimate().valid


def test_audio_clock_compares_independent_adc_and_dac_rates():
    from awavesq.core.audio_clock import compare_clock_domains

    def measured(rate_hz):
        estimator = AudioClockDriftEstimator(48_000)
        for index in range(21):
            estimator.add_observation(
                round(index * 0.25 * rate_hz), round(index * 0.25 * 1e9)
            )
        return estimator.estimate()

    comparison = compare_clock_domains(measured(48_000 * 1.0001), measured(48_000 * 0.9999))
    assert comparison.relative_drift_ppm == pytest.approx(200.04, abs=1.5)


def test_audio_clock_refuses_to_compare_invalid_estimates():
    from awavesq.core.audio_clock import compare_clock_domains

    invalid = AudioClockDriftEstimator(48_000).estimate()
    with pytest.raises(ValueError, match="must be valid"):
        compare_clock_domains(invalid, invalid)



def test_periodic_reference_is_resampled_to_adc_clock_and_frame_origin():
    import numpy as np

    from awavesq.core.audio_clock import (
        AudioClockAlignment,
        ClockTimelineEstimate,
        build_periodic_reference_on_capture_timeline,
    )

    capture = ClockTimelineEstimate(
        48_000, 48_000.0, 1_000_000_000.0, 0.01, 0.01, 21, 5.0, True, 0.01
    )
    playback = ClockTimelineEstimate(
        48_000, 48_048.0, 999_000_000.0, 0.01, 0.01, 21, 5.0, True, 0.01
    )
    alignment = AudioClockAlignment(
        capture, playback, 1.5, 0.1, True, 0.01
    )
    reference = build_periodic_reference_on_capture_timeline(
        np.array([0.0, 1.0, 0.0, -1.0], dtype=np.float32),
        capture_first_frame_index=3,
        capture_frame_count=4,
        alignment=alignment,
    )
    expected_positions = np.array([0.503, 1.504, 2.505, 3.506])
    expected = np.sin((2.0 * np.pi / 4.0) * expected_positions)
    np.testing.assert_allclose(reference, expected, atol=2e-4)
    assert not reference.flags.writeable


def test_periodic_reference_requires_valid_clock_alignment():
    import numpy as np

    from awavesq.core.audio_clock import (
        AudioClockAlignment,
        ClockTimelineEstimate,
        build_periodic_reference_on_capture_timeline,
    )

    invalid = ClockTimelineEstimate(
        48_000, float("nan"), float("nan"), float("inf"), float("inf"), 0, 0.0, False, float("inf")
    )
    alignment = AudioClockAlignment(invalid, invalid, float("nan"), float("inf"), False)
    with pytest.raises(ValueError, match="valid ADC/DAC timeline alignment"):
        build_periodic_reference_on_capture_timeline(
            np.ones(1024, dtype=np.float32),
            capture_first_frame_index=0,
            capture_frame_count=1024,
            alignment=alignment,
        )



def test_periodic_reference_rejects_accumulated_clock_rate_uncertainty():
    import numpy as np

    from awavesq.core.audio_clock import (
        AudioClockAlignment,
        ClockTimelineEstimate,
        build_periodic_reference_on_capture_timeline,
    )

    capture = ClockTimelineEstimate(
        48_000, 48_000.0, 1_000_000_000.0, 0.01, 0.01, 21, 5.0, True, 10.0
    )
    playback = ClockTimelineEstimate(
        48_000, 48_000.0, 1_000_000_000.0, 0.01, 0.01, 21, 5.0, True, 10.0
    )
    alignment = AudioClockAlignment(capture, playback, 0.0, 0.1, True, 14.14)
    with pytest.raises(ValueError, match="alignment uncertainty"):
        build_periodic_reference_on_capture_timeline(
            np.ones(1024, dtype=np.float32),
            capture_first_frame_index=0,
            capture_frame_count=480_000,
            alignment=alignment,
        )



def test_periodic_reference_sinc_interpolation_preserves_near_nyquist_tone():
    import numpy as np

    from awavesq.core.audio_clock import (
        AudioClockAlignment,
        ClockTimelineEstimate,
        build_periodic_reference_on_capture_timeline,
    )

    capture = ClockTimelineEstimate(
        48_000, 48_000.0, 1_000_000_000.0, 0.001, 0.001, 32, 4.0, True, 0.001
    )
    playback = ClockTimelineEstimate(
        48_000, 48_000.0, 1_000_000_000.0, 0.001, 0.001, 32, 4.0, True, 0.001
    )
    alignment = AudioClockAlignment(capture, playback, 0.5, 0.01, True, 0.001)
    indices = np.arange(32, dtype=np.float64)
    period = np.sin(2.0 * np.pi * 13.0 * indices / 32.0).astype(np.float32)
    result = build_periodic_reference_on_capture_timeline(
        period,
        capture_first_frame_index=0,
        capture_frame_count=32,
        alignment=alignment,
    )
    expected = np.sin(2.0 * np.pi * 13.0 * (indices + 0.5) / 32.0)
    np.testing.assert_allclose(result, expected, atol=2e-4)
