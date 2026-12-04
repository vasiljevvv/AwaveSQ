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
