"""Numerical and dependency-boundary tests for migrated Sweep core."""
import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from awavesq.core import sweep


ROOT = Path(__file__).resolve().parents[1]


def _analysis(magnitude_db: float, phase_rad: float = 0.0) -> sweep.SweepAnalysis:
    frequencies = np.geomspace(100.0, 10_000.0, 300)
    return sweep.SweepAnalysis(
        frequencies_hz=frequencies,
        magnitude_db=np.full(frequencies.size, magnitude_db),
        phase_rad=np.full(frequencies.size, phase_rad),
        group_delay_ms=np.zeros(frequencies.size),
        impulse_response=np.zeros(64),
        impulse_time_seconds=np.arange(64) / 48_000,
        arrival_delay_ms=0.0,
        clock_drift_ppm=0.0,
        timing_markers=sweep.TimingMarkers(0, 1, 1, 1, 0.0, 1.0, 1.0),
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )


def test_sweep_core_has_no_ui_audio_device_or_file_io_imports() -> None:
    source = (ROOT / "src" / "awavesq" / "core" / "sweep.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    forbidden = {
        "sounddevice", "pyaudio", "PySide6", "PyQt5", "PyQt6",
        "matplotlib", "scipy.io", "wave", "json", "pathlib",
    }
    assert not {
        name for name in imported
        if any(name == blocked or name.startswith(blocked + ".") for blocked in forbidden)
    }


def test_sweep_stimulus_has_separate_sweep_and_reference_channels() -> None:
    stimulus = sweep.build_sweep_stimulus(
        48_000, sweep_duration_seconds=0.5,
        start_frequency_hz=40.0, end_frequency_hz=18_000.0,
        sweep_channel=0,
    )
    assert stimulus.audio.ndim == 2 and stimulus.audio.shape[1] == 2
    assert np.any(stimulus.audio[:, 0] != 0)
    assert np.any(stimulus.audio[:, 1] != 0)
    assert stimulus.reference_channel == 1
    assert stimulus.sweep_start_sample > stimulus.marker_start_sample


def test_sweep_rejects_invalid_channel_and_nyquist_range() -> None:
    with pytest.raises(ValueError):
        sweep.build_sweep_stimulus(sweep_channel=2)
    with pytest.raises(ValueError):
        sweep.build_sweep_stimulus(end_frequency_hz=24_000.0)


def test_timing_marker_detection_recovers_known_separation() -> None:
    marker = sweep._make_marker(48_000, 0.025, 1_500.0, 12_000.0, -12.0)
    recording = np.zeros(30_000, dtype=np.float64)
    first, second = 1_000, 16_000
    recording[first:first + marker.size] = marker
    recording[second:second + marker.size] = marker
    result = sweep.detect_timing_markers(
        recording, marker, second - first,
        first_search_samples=5_000, sample_rate=48_000,
    )
    assert result.first_sample == first
    assert result.second_sample == second
    assert abs(result.drift_ppm) < 1e-9
    assert result.correlation_first > 0.9
    assert result.correlation_second > 0.9


def test_timing_marker_detection_rejects_non_finite_samples() -> None:
    marker = np.ones(64)
    recording = np.zeros(1_000)
    recording[100] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        sweep.detect_timing_markers(recording, marker, 500)


def test_clock_drift_correction_changes_sample_count_consistently() -> None:
    markers = sweep.TimingMarkers(
        first_sample=100,
        second_sample=10_110,
        expected_separation_samples=10_000,
        observed_separation_samples=10_010,
        drift_ppm=1_000.0,
        correlation_first=1.0,
        correlation_second=1.0,
    )
    corrected, drift = sweep.correct_clock_drift(np.zeros(20_000), markers)
    assert corrected.size == int(np.ceil(20_000 * 10_000 / 10_010))
    assert drift == 1_000.0


def test_clock_drift_resampling_preserves_multitone_frequency_and_phase() -> None:
    sample_rate = 48_000
    drift_ratio = 1.001
    sample_count = int(sample_rate * 1.25)
    recorded_time = np.arange(sample_count, dtype=np.float64) / (
        sample_rate * drift_ratio
    )
    frequencies = (317.0, 1_003.0, 7_913.0)
    phases = (0.2, -0.7, 1.1)
    recording = sum(
        np.sin(2.0 * np.pi * frequency * recorded_time + phase)
        for frequency, phase in zip(frequencies, phases, strict=True)
    )
    markers = sweep.TimingMarkers(
        first_sample=100,
        second_sample=48_148,
        expected_separation_samples=48_000,
        observed_separation_samples=48_048,
        drift_ppm=1_000.0,
        correlation_first=0.99,
        correlation_second=0.99,
    )

    corrected, reported_drift = sweep.correct_clock_drift(recording, markers)
    corrected_time = np.arange(corrected.size, dtype=np.float64) / sample_rate
    expected = sum(
        np.sin(2.0 * np.pi * frequency * corrected_time + phase)
        for frequency, phase in zip(frequencies, phases, strict=True)
    )
    stable = (corrected_time >= 0.1) & (corrected_time <= 1.0)

    assert reported_drift == pytest.approx(1_000.0)
    assert corrected.size == int(np.ceil(sample_count * 48_000 / 48_048))
    assert np.sqrt(np.mean((corrected[stable] - expected[stable]) ** 2)) < 0.015


def test_deconvolution_returns_finite_impulse_response() -> None:
    stimulus = sweep.build_sweep_stimulus(
        48_000, sweep_duration_seconds=0.5,
        start_frequency_hz=40.0, end_frequency_hz=18_000.0,
    )
    recording = np.zeros(stimulus.sweep.size + 2_000)
    recording[:stimulus.sweep.size] = stimulus.sweep
    impulse, arrival = sweep.deconvolve_sweep(
        recording, stimulus.sweep, stimulus.inverse_sweep, 0
    )
    assert impulse.size >= 32
    assert np.isfinite(impulse).all()
    assert 0 <= arrival < impulse.size


def test_phase_unwrap_restarts_after_invalid_snr_gap() -> None:
    wrapped = np.array([0.0, 2.8, -2.9, -2.8, -0.2, 2.4])
    valid = np.array([True, True, False, True, True, True])

    result = sweep.unwrap_phase_valid_segments(wrapped, valid)

    np.testing.assert_allclose(result[:2], np.unwrap(wrapped[:2]))
    assert result[2] == wrapped[2]
    np.testing.assert_allclose(result[3:], np.unwrap(wrapped[3:]))
    assert not result.flags.writeable


def test_phase_unwrap_rejects_non_boolean_mask() -> None:
    with pytest.raises(TypeError, match="boolean"):
        sweep.unwrap_phase_valid_segments(
            np.zeros(3), np.array([1, 1, 0], dtype=np.int8)
        )


def test_phase_alignment_reports_small_residual() -> None:
    frequency = 500.0
    result = sweep.calculate_phase_alignment(
        reference_phase_rad=0.8,
        measured_phase_rad=-0.4,
        frequency_hz=frequency,
        arrival_difference_ms=0.0,
    )
    assert abs(result.residual_phase_deg) < 1e-8


def test_phase_interpolation_is_log_frequency_and_rejects_extrapolation() -> None:
    analysis = _analysis(0.0)
    analysis = sweep.SweepAnalysis(
        frequencies_hz=np.array([100.0, 1_000.0, 10_000.0]),
        magnitude_db=np.zeros(3),
        phase_rad=np.array([0.0, 1.0, 2.0]),
        group_delay_ms=np.zeros(3),
        impulse_response=np.zeros(64),
        impulse_time_seconds=np.arange(64) / 48_000,
        arrival_delay_ms=0.0,
        clock_drift_ppm=0.0,
        timing_markers=analysis.timing_markers,
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )
    assert abs(sweep.phase_at_frequency(analysis, 1_000.0) - 1.0) < 1e-12
    with pytest.raises(ValueError, match="вне измеренного диапазона"):
        sweep.phase_at_frequency(analysis, 20_000.0)


def test_coherent_sum_of_equal_in_phase_sources_adds_six_db() -> None:
    result = sweep.coherent_sum_responses(
        {"left": _analysis(0.0), "right": _analysis(0.0)},
        frequency_min_hz=200.0, frequency_max_hz=8_000.0, points=512,
    )
    np.testing.assert_allclose(result.magnitude_db, 20.0 * np.log10(2.0), atol=1e-10)


def test_coherent_sum_of_opposite_phase_sources_cancels() -> None:
    result = sweep.coherent_sum_responses(
        {"a": _analysis(0.0, 0.0), "b": _analysis(0.0, np.pi)},
        frequency_min_hz=200.0, frequency_max_hz=8_000.0, points=128,
    )
    assert np.all(result.magnitude_db <= -150.0)


def test_coherent_sum_rejects_invalid_magnitude_bins() -> None:
    base = _analysis(0.0)
    mask = np.ones(base.frequencies_hz.shape, dtype=bool)
    mask[119:182] = False
    invalid_magnitude = replace(base, magnitude_valid_mask=mask)

    low = float(base.frequencies_hz[120])
    high = float(base.frequencies_hz[180])
    with pytest.raises(ValueError, match="АЧХ Sweep.*недостоверна"):
        sweep.coherent_sum_responses(
            {"invalid": invalid_magnitude, "reference": base},
            frequency_min_hz=low,
            frequency_max_hz=high,
            points=128,
        )


def test_coherent_sum_exact_valid_bin_does_not_require_invalid_predecessor() -> None:
    base = _analysis(0.0)
    mask = np.ones(base.frequencies_hz.shape, dtype=bool)
    mask[119] = False
    analysis = replace(base, magnitude_valid_mask=mask)

    result = sweep.coherent_sum_responses(
        {"masked": analysis, "reference": base},
        frequency_min_hz=float(base.frequencies_hz[120]),
        frequency_max_hz=float(base.frequencies_hz[180]),
        points=128,
    )
    assert np.isfinite(result.magnitude_db).all()


def test_coherent_sum_allows_valid_magnitude_mask() -> None:
    base = _analysis(0.0)
    valid = replace(base, magnitude_valid_mask=np.ones(base.frequencies_hz.shape, dtype=bool))
    result = sweep.coherent_sum_responses(
        {"left": valid, "right": base},
        frequency_min_hz=200.0,
        frequency_max_hz=8_000.0,
        points=128,
    )
    np.testing.assert_allclose(result.magnitude_db, 20.0 * np.log10(2.0), atol=1e-10)


def test_coherent_sum_rejects_non_overlapping_frequency_bands() -> None:
    first = _analysis(0.0)
    second = sweep.SweepAnalysis(
        frequencies_hz=np.geomspace(20_000.0, 30_000.0, 100),
        magnitude_db=np.zeros(100), phase_rad=np.zeros(100),
        group_delay_ms=np.zeros(100), impulse_response=np.zeros(64),
        impulse_time_seconds=np.arange(64) / 48_000,
        arrival_delay_ms=0.0, clock_drift_ppm=0.0,
        timing_markers=first.timing_markers,
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )
    with pytest.raises(ValueError, match="общего частотного диапазона"):
        sweep.coherent_sum_responses({"a": first, "b": second})


def test_timing_markers_reject_zero_marker_separation() -> None:
    with pytest.raises(ValueError, match="ordered and non-negative"):
        sweep.TimingMarkers(0, 0, 1000, 0, 0.0, 1.0, 1.0)


def test_coherent_sum_rejects_duplicate_frequency_bins() -> None:
    base = _analysis(0.0)
    invalid = sweep.SweepAnalysis(
        frequencies_hz=np.array([100.0, 200.0, 200.0, 400.0]),
        magnitude_db=np.zeros(4), phase_rad=np.zeros(4),
        group_delay_ms=np.zeros(4), impulse_response=np.zeros(64),
        impulse_time_seconds=np.arange(64) / 48_000,
        arrival_delay_ms=0.0, clock_drift_ppm=0.0,
        timing_markers=base.timing_markers,
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )
    with pytest.raises(ValueError, match="дубликаты"):
        sweep.coherent_sum_responses({"valid": base, "invalid": invalid})



def test_coherent_sum_rejects_non_boolean_polarity() -> None:
    with pytest.raises(TypeError, match="Polarity"):
        sweep.coherent_sum_responses(
            {"a": _analysis(0.0), "b": _analysis(0.0)},
            polarity_inverted={"a": "false"},
        )


def test_coherent_sum_rejects_unknown_adjustment_component() -> None:
    with pytest.raises(ValueError, match="неизвестный ID"):
        sweep.coherent_sum_responses(
            {"a": _analysis(0.0), "b": _analysis(0.0)},
            gains_db={"missing": -3.0},
        )


def test_coherent_sum_requires_integer_point_count() -> None:
    with pytest.raises(TypeError, match="целым числом"):
        sweep.coherent_sum_responses(
            {"a": _analysis(0.0), "b": _analysis(0.0)},
            points=512.5,
        )



@pytest.mark.parametrize("recording", [
    np.zeros((4096, 2), dtype=np.float32),
    np.zeros((2, 2048), dtype=np.float32),
])
def test_sweep_marker_detection_rejects_multichannel_recording(recording) -> None:
    marker = sweep._make_marker(48_000, 0.025, 1_500.0, 12_000.0, -12.0)
    with pytest.raises(ValueError, match="монофоническим"):
        sweep.detect_timing_markers(recording, marker, 2_000)


def test_sweep_accepts_single_channel_column_capture() -> None:
    marker = sweep._make_marker(48_000, 0.025, 1_500.0, 12_000.0, -12.0)
    recording = np.zeros((30_000, 1), dtype=np.float32)
    first, second = 1_000, 16_000
    recording[first:first + marker.size, 0] = marker
    recording[second:second + marker.size, 0] = marker
    result = sweep.detect_timing_markers(
        recording, marker, second - first,
        first_search_samples=5_000, sample_rate=48_000,
    )
    assert result.first_sample == first
    assert result.second_sample == second


def test_sweep_rejects_fractional_sample_rate() -> None:
    with pytest.raises(TypeError, match="целым числом"):
        sweep.build_sweep_stimulus(sample_rate=48_000.5)


def test_deconvolution_rejects_multichannel_input() -> None:
    stimulus = sweep.build_sweep_stimulus(
        48_000, sweep_duration_seconds=0.5,
        start_frequency_hz=40.0, end_frequency_hz=18_000.0,
    )
    recording = np.zeros((stimulus.sweep.size + 2_000, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="монофоническим"):
        sweep.deconvolve_sweep(
            recording, stimulus.sweep, stimulus.inverse_sweep, 0
        )


def test_deconvolution_rejects_fractional_start_sample() -> None:
    stimulus = sweep.build_sweep_stimulus(
        48_000, sweep_duration_seconds=0.5,
        start_frequency_hz=40.0, end_frequency_hz=18_000.0,
    )
    recording = np.zeros(stimulus.sweep.size + 2_000, dtype=np.float32)
    with pytest.raises(TypeError, match="целым числом"):
        sweep.deconvolve_sweep(
            recording, stimulus.sweep, stimulus.inverse_sweep, 1.5
        )



def test_clock_drift_correction_rejects_multichannel_recording() -> None:
    markers = sweep.TimingMarkers(100, 1_100, 1_000, 1_000, 0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="монофоническим"):
        sweep.correct_clock_drift(np.zeros((4_000, 2)), markers)


def test_sweep_analysis_rejects_multichannel_recording() -> None:
    stimulus = sweep.build_sweep_stimulus(
        48_000, sweep_duration_seconds=0.5,
        start_frequency_hz=40.0, end_frequency_hz=18_000.0,
    )
    recording = np.zeros((stimulus.audio.shape[0], 2), dtype=np.float32)
    with pytest.raises(ValueError, match="монофоническим"):
        sweep.analyze_sweep_recording(recording, stimulus)



def test_phase_interpolation_rejects_mismatched_vector_shapes() -> None:
    base = _analysis(0.0)
    malformed = sweep.SweepAnalysis(
        frequencies_hz=base.frequencies_hz,
        magnitude_db=base.magnitude_db,
        phase_rad=np.zeros(10),
        group_delay_ms=base.group_delay_ms,
        impulse_response=base.impulse_response,
        impulse_time_seconds=base.impulse_time_seconds,
        arrival_delay_ms=0.0,
        clock_drift_ppm=0.0,
        timing_markers=base.timing_markers,
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )
    with pytest.raises(ValueError, match="одинаковую одномерную форму"):
        sweep.phase_at_frequency(malformed, 1_000.0)


def test_phase_interpolation_rejects_duplicate_frequency_bins() -> None:
    base = _analysis(0.0)
    malformed = sweep.SweepAnalysis(
        frequencies_hz=np.array([100.0, 200.0, 200.0, 400.0]),
        magnitude_db=np.zeros(4),
        phase_rad=np.zeros(4),
        group_delay_ms=np.zeros(4),
        impulse_response=base.impulse_response,
        impulse_time_seconds=base.impulse_time_seconds,
        arrival_delay_ms=0.0,
        clock_drift_ppm=0.0,
        timing_markers=base.timing_markers,
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )
    with pytest.raises(ValueError, match="дубликаты"):
        sweep.phase_at_frequency(malformed, 200.0)


def test_coherent_sum_rejects_mismatched_frequency_magnitude_phase_shapes() -> None:
    base = _analysis(0.0)
    malformed = sweep.SweepAnalysis(
        frequencies_hz=base.frequencies_hz,
        magnitude_db=np.zeros(10),
        phase_rad=base.phase_rad,
        group_delay_ms=base.group_delay_ms,
        impulse_response=base.impulse_response,
        impulse_time_seconds=base.impulse_time_seconds,
        arrival_delay_ms=0.0,
        clock_drift_ppm=0.0,
        timing_markers=base.timing_markers,
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )
    with pytest.raises(ValueError, match="одинаковую 1D-форму"):
        sweep.coherent_sum_responses({"a": base, "b": malformed})



def test_sweep_rejects_boolean_channel_index() -> None:
    with pytest.raises(TypeError, match="целым индексом"):
        sweep.build_sweep_stimulus(sweep_channel=True)


def test_timing_marker_detection_rejects_fractional_search_window() -> None:
    marker = sweep._make_marker(48_000, 0.025, 1_500.0, 12_000.0, -12.0)
    recording = np.zeros(30_000, dtype=np.float64)
    with pytest.raises(TypeError, match="целым числом отсчётов"):
        sweep.detect_timing_markers(
            recording, marker, 15_000, first_search_samples=1_000.5
        )


@pytest.mark.parametrize("bad_signal", [
    np.ones(4096, dtype=bool),
    np.full(4096, "0.25"),
    np.ones(4096, dtype=np.complex128),
])
def test_sweep_rejects_non_real_recording_dtype(bad_signal) -> None:
    with pytest.raises(TypeError, match="вещественные числовые"):
        sweep.deconvolve_sweep(
            bad_signal, np.ones(1024), np.ones(1024), 0
        )


def test_timing_markers_reject_inconsistent_drift_and_separation() -> None:
    with pytest.raises(ValueError, match="drift"):
        sweep.TimingMarkers(0, 1001, 1000, 1001, 0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="separation"):
        sweep.TimingMarkers(0, 1000, 1000, 999, -1000.0, 1.0, 1.0)


def test_timing_markers_reject_boolean_sample_indices() -> None:
    with pytest.raises(TypeError, match="integers"):
        sweep.TimingMarkers(False, 1000, 1000, 1000, 0.0, 1.0, 1.0)


def test_timing_marker_detection_uses_normalized_correlation() -> None:
    marker = sweep._make_marker(48_000, 0.025, 1_500.0, 12_000.0, -12.0)
    rng = np.random.default_rng(20261203)
    recording = rng.normal(0.0, 0.002, 40_000)
    first, second = 1_000, 21_000
    recording[first:first + marker.size] += marker * 0.2
    recording[second:second + marker.size] += marker * 0.2
    # A louder but unrelated transient must not win solely on absolute level.
    recording[9_000:9_000 + marker.size] += rng.normal(0.0, 0.3, marker.size)
    result = sweep.detect_timing_markers(
        recording, marker, second - first,
        first_search_samples=5_000, sample_rate=48_000,
    )
    assert result.first_sample == first
    assert result.second_sample == second
    assert 0.0 <= result.correlation_first <= 1.0
    assert 0.0 <= result.correlation_second <= 1.0


def test_timing_marker_detection_correlation_is_amplitude_scale_invariant() -> None:
    marker = sweep._make_marker(48_000, 0.025, 1_500.0, 12_000.0, -12.0)
    recording = np.zeros(30_000, dtype=np.float64)
    first, second = 1_000, 16_000
    recording[first:first + marker.size] = marker
    recording[second:second + marker.size] = marker
    baseline = sweep.detect_timing_markers(
        recording, marker, second - first,
        first_search_samples=5_000, sample_rate=48_000,
    )
    scaled = sweep.detect_timing_markers(
        recording * 0.001, marker, second - first,
        first_search_samples=5_000, sample_rate=48_000,
    )
    assert (scaled.first_sample, scaled.second_sample) == (first, second)
    assert scaled.correlation_first == pytest.approx(baseline.correlation_first, abs=1e-9)
    assert scaled.correlation_second == pytest.approx(baseline.correlation_second, abs=1e-9)


@pytest.mark.parametrize("bad_value", [True, "48000", complex(48_000, 1)])
def test_sweep_stimulus_rejects_non_real_guard_and_tail(bad_value) -> None:
    with pytest.raises((TypeError, ValueError)):
        sweep.build_sweep_stimulus(guard_seconds=bad_value)
    with pytest.raises((TypeError, ValueError)):
        sweep.build_sweep_stimulus(tail_seconds=bad_value)


def test_phase_alignment_rejects_boolean_and_text_inputs() -> None:
    with pytest.raises(TypeError):
        sweep.calculate_phase_alignment(True, 0.0, 500.0)
    with pytest.raises(TypeError):
        sweep.calculate_phase_alignment(0.0, 0.0, "500")


def test_coherent_sum_rejects_boolean_gain_and_complex_measurement_arrays() -> None:
    with pytest.raises(TypeError, match="Gain"):
        sweep.coherent_sum_responses(
            {"a": _analysis(0.0), "b": _analysis(0.0)},
            gains_db={"a": True},
        )
    base = _analysis(0.0)
    complex_analysis = sweep.SweepAnalysis(
        frequencies_hz=base.frequencies_hz,
        magnitude_db=base.magnitude_db.astype(np.complex128) + 1j,
        phase_rad=base.phase_rad,
        group_delay_ms=base.group_delay_ms,
        impulse_response=base.impulse_response,
        impulse_time_seconds=base.impulse_time_seconds,
        arrival_delay_ms=0.0,
        clock_drift_ppm=0.0,
        timing_markers=base.timing_markers,
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )
    with pytest.raises(TypeError, match="вещественные числовые"):
        sweep.coherent_sum_responses({"a": base, "b": complex_analysis})


def test_deconvolution_estimates_fractional_sample_arrival() -> None:
    from scipy.signal import fftconvolve

    stimulus = sweep.build_sweep_stimulus(
        48_000, sweep_duration_seconds=0.5,
        start_frequency_hz=40.0, end_frequency_hz=18_000.0,
    )
    fractional_delay = 32.35
    tap_indices = np.arange(65, dtype=np.float64)
    delay_kernel = np.sinc(tap_indices - fractional_delay) * np.hanning(65)
    delay_kernel /= np.sum(delay_kernel)
    recording = fftconvolve(stimulus.sweep, delay_kernel, mode="full")
    recording = np.pad(recording, (0, 2_000))
    _, arrival = sweep.deconvolve_sweep(
        recording, stimulus.sweep, stimulus.inverse_sweep, 0
    )
    assert arrival == pytest.approx(fractional_delay, abs=0.25)


def test_deconvolution_recovers_complex_transfer_with_fractional_delay_and_reflection() -> None:
    from scipy.signal import fftconvolve

    sample_rate = 48_000
    stimulus = sweep.build_sweep_stimulus(
        sample_rate,
        sweep_duration_seconds=1.0,
        start_frequency_hz=40.0,
        end_frequency_hz=18_000.0,
        sweep_level_dbfs=-18.0,
    )
    expected_ir = np.zeros(192, dtype=np.float64)
    tap_indices = np.arange(65, dtype=np.float64)
    direct_delay = 32.35
    reflection_delay = 104.6
    direct = np.sinc(tap_indices - direct_delay) * np.hanning(65)
    reflection = np.sinc(tap_indices - (reflection_delay - 64.0)) * np.hanning(65)
    direct /= np.sum(direct)
    reflection /= np.sum(reflection)
    expected_ir[:65] += direct
    expected_ir[64:129] += 0.28 * reflection

    recording = fftconvolve(stimulus.sweep, expected_ir, mode="full")
    recording = np.pad(recording, (0, 2_000))
    recovered_ir, peak_arrival = sweep.deconvolve_sweep(
        recording, stimulus.sweep, stimulus.inverse_sweep, 0
    )

    fft_size = 16_384
    expected_transfer = np.fft.rfft(expected_ir, n=fft_size)
    recovered_transfer = np.fft.rfft(recovered_ir, n=fft_size)
    frequencies = np.fft.rfftfreq(fft_size, 1.0 / sample_rate)
    reliable = (
        (frequencies >= 500.0)
        & (frequencies <= 12_000.0)
        & (np.abs(expected_transfer) >= np.max(np.abs(expected_transfer)) * 0.08)
    )
    scale = np.vdot(expected_transfer[reliable], recovered_transfer[reliable]) / np.vdot(
        expected_transfer[reliable], expected_transfer[reliable]
    )
    relative_complex_error = np.linalg.norm(
        recovered_transfer[reliable] - scale * expected_transfer[reliable]
    ) / np.linalg.norm(recovered_transfer[reliable])

    assert peak_arrival == pytest.approx(direct_delay, abs=0.3)
    assert relative_complex_error < 0.08


def test_timing_marker_detection_is_invariant_to_dc_offset() -> None:
    marker = sweep._make_marker(48_000, 0.025, 1_500.0, 12_000.0, -12.0)
    recording = np.zeros(30_000, dtype=np.float64)
    first, second = 1_000, 16_000
    recording[first:first + marker.size] = marker
    recording[second:second + marker.size] = marker
    baseline = sweep.detect_timing_markers(
        recording, marker, second - first,
        first_search_samples=5_000, sample_rate=48_000,
    )
    offset = sweep.detect_timing_markers(
        recording + 2.5, marker, second - first,
        first_search_samples=5_000, sample_rate=48_000,
    )
    assert (offset.first_sample, offset.second_sample) == (first, second)
    assert offset.correlation_first == pytest.approx(baseline.correlation_first, abs=1e-8)
    assert offset.correlation_second == pytest.approx(baseline.correlation_second, abs=1e-8)


@pytest.mark.parametrize("field", ["frequencies_hz", "magnitude_db", "phase_rad"])
def test_coherent_sum_rejects_non_finite_measurement_vectors(field) -> None:
    base = _analysis(0.0)
    values = {
        "frequencies_hz": base.frequencies_hz.copy(),
        "magnitude_db": base.magnitude_db.copy(),
        "phase_rad": base.phase_rad.copy(),
    }
    values[field][10] = np.nan
    malformed = sweep.SweepAnalysis(
        frequencies_hz=values["frequencies_hz"],
        magnitude_db=values["magnitude_db"],
        phase_rad=values["phase_rad"],
        group_delay_ms=base.group_delay_ms,
        impulse_response=base.impulse_response,
        impulse_time_seconds=base.impulse_time_seconds,
        arrival_delay_ms=0.0,
        clock_drift_ppm=0.0,
        timing_markers=base.timing_markers,
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )
    with pytest.raises(ValueError, match="NaN/Inf"):
        sweep.coherent_sum_responses({"valid": base, "invalid": malformed})


def test_phase_interpolation_rejects_negative_frequency_bins() -> None:
    base = _analysis(0.0)
    malformed = sweep.SweepAnalysis(
        frequencies_hz=np.array([-100.0, 100.0, 200.0]),
        magnitude_db=np.zeros(3),
        phase_rad=np.zeros(3),
        group_delay_ms=np.zeros(3),
        impulse_response=base.impulse_response,
        impulse_time_seconds=base.impulse_time_seconds,
        arrival_delay_ms=0.0,
        clock_drift_ppm=0.0,
        timing_markers=base.timing_markers,
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )
    with pytest.raises(ValueError, match="отрицательные частоты"):
        sweep.phase_at_frequency(malformed, 150.0)


def test_phase_at_frequency_interpolates_in_linear_hz_for_pure_delay() -> None:
    base = _analysis(0.0)
    frequencies = np.array([100.0, 1_000.0, 10_000.0])
    delay_seconds = 0.002
    phase = -2.0 * np.pi * frequencies * delay_seconds
    analysis = sweep.SweepAnalysis(
        frequencies_hz=frequencies,
        magnitude_db=np.zeros(3),
        phase_rad=phase,
        group_delay_ms=np.full(3, delay_seconds * 1000.0),
        impulse_response=base.impulse_response,
        impulse_time_seconds=base.impulse_time_seconds,
        arrival_delay_ms=delay_seconds * 1000.0,
        clock_drift_ppm=0.0,
        timing_markers=base.timing_markers,
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )
    query_hz = 5_500.0
    actual = sweep.phase_at_frequency(analysis, query_hz)
    expected = -2.0 * np.pi * query_hz * delay_seconds
    assert actual == pytest.approx(expected, abs=1e-12)


def test_coherent_sum_phase_interpolation_preserves_pure_delay() -> None:
    base = _analysis(0.0)
    frequencies = np.array([100.0, 1_000.0, 10_000.0])
    delay_seconds = 0.002
    phase = -2.0 * np.pi * frequencies * delay_seconds
    delayed = sweep.SweepAnalysis(
        frequencies_hz=frequencies,
        magnitude_db=np.zeros(3),
        phase_rad=phase,
        group_delay_ms=np.full(3, delay_seconds * 1000.0),
        impulse_response=base.impulse_response,
        impulse_time_seconds=base.impulse_time_seconds,
        arrival_delay_ms=delay_seconds * 1000.0,
        clock_drift_ppm=0.0,
        timing_markers=base.timing_markers,
        timing_reference_id="right_cdt",
        timing_session_id="session-001",
    )
    result = sweep.coherent_sum_responses(
        {"a": delayed, "b": delayed},
        frequency_min_hz=200.0,
        frequency_max_hz=8_000.0,
        points=512,
    )
    np.testing.assert_allclose(
        result.magnitude_db, 20.0 * np.log10(2.0), atol=1e-10
    )
    np.testing.assert_allclose(
        result.phase_rad,
        -2.0 * np.pi * result.frequencies_hz * delay_seconds,
        atol=1e-10,
    )



def test_impulse_response_gate_keeps_early_direct_arrival_at_unity() -> None:
    from awavesq.core.sweep import _impulse_response_gate

    sample_rate = 48_000
    arrival = 4_800  # 100 ms into a 1 s IR, representative of the Sweep pre-roll.
    impulse = np.zeros(sample_rate, dtype=np.float64)
    impulse[arrival] = 1.0
    gate = _impulse_response_gate(impulse, arrival, sample_rate)

    assert gate[arrival] == pytest.approx(1.0)
    assert gate[arrival - 1] == pytest.approx(1.0)
    assert gate[0] == 0.0
    assert gate[arrival + int(0.5 * sample_rate) - 1] == pytest.approx(0.0, abs=1e-12)
    assert np.max(np.abs(impulse * gate)) == pytest.approx(1.0)


def test_impulse_response_gate_rejects_invalid_gate_parameters() -> None:
    from awavesq.core.sweep import _impulse_response_gate

    impulse = np.zeros(48_000, dtype=np.float64)
    with pytest.raises(ValueError, match="pre ≥ 0"):
        _impulse_response_gate(impulse, 4_800, 48_000, pre_ms=-1.0)
    with pytest.raises(ValueError, match="pre ≥ 0"):
        _impulse_response_gate(impulse, 4_800, 48_000, post_ms=10.0, fade_ms=20.0)



def test_timing_marker_detection_rejects_low_confidence_noise() -> None:
    marker = sweep._make_marker(48_000, 0.025, 1_500.0, 12_000.0, -12.0)
    rng = np.random.default_rng(20261204)
    recording = rng.normal(0.0, 0.01, 50_000)
    with pytest.raises(ValueError, match="Недостаточная достоверность временных маркеров"):
        sweep.detect_timing_markers(
            recording,
            marker,
            expected_separation_samples=20_000,
            first_search_samples=5_000,
            sample_rate=48_000,
            min_correlation=0.2,
        )


def test_timing_marker_detection_validates_confidence_threshold() -> None:
    marker = sweep._make_marker(48_000, 0.025, 1_500.0, 12_000.0, -12.0)
    with pytest.raises(ValueError, match="диапазоне 0..1"):
        sweep.detect_timing_markers(
            np.zeros(50_000), marker, 20_000, min_correlation=1.1
        )



def test_coherent_sum_rejects_missing_or_mismatched_timing_identity() -> None:
    from dataclasses import replace

    first = _analysis(0.0)
    different_reference = replace(first, timing_reference_id="other_reference")
    with pytest.raises(ValueError, match="разными временными опорами"):
        sweep.coherent_sum_responses({"first": first, "second": different_reference})

    unknown = replace(first, timing_reference_id=None, timing_session_id=None)
    with pytest.raises(ValueError, match="отсутствует ID общей временной опоры"):
        sweep.coherent_sum_responses({"first": first, "second": unknown})


def test_analyze_sweep_recording_recovers_synthetic_delayed_system_end_to_end() -> None:
    stimulus = sweep.build_sweep_stimulus(
        48_000,
        sweep_duration_seconds=1.0,
        start_frequency_hz=30.0,
        end_frequency_hz=18_000.0,
        sweep_level_dbfs=-18.0,
        marker_level_dbfs=-12.0,
        guard_seconds=0.2,
        tail_seconds=0.5,
    )
    system_ir = np.zeros(512, dtype=np.float64)
    system_ir[240] = 0.5  # 5 ms after playback start
    reference_ir = np.zeros(512, dtype=np.float64)
    reference_ir[480] = 0.4  # 10 ms timing-reference path
    sweep_capture = sweep.fftconvolve(stimulus.audio[:, 0], system_ir, mode="full")
    marker_capture = sweep.fftconvolve(stimulus.audio[:, 1], reference_ir, mode="full")
    recording = np.zeros(max(sweep_capture.size, marker_capture.size))
    recording[:sweep_capture.size] += sweep_capture
    recording[:marker_capture.size] += marker_capture

    result = sweep.analyze_sweep_recording(
        recording,
        stimulus,
        timing_reference_id="right_cdt",
        timing_session_id="synthetic-session",
        ir_gate_post_ms=100.0,
        ir_gate_fade_ms=10.0,
    )
    assert result.arrival_delay_ms == pytest.approx(-5.0, abs=0.05)
    assert result.clock_drift_ppm == pytest.approx(0.0, abs=1.0)
    band = (result.frequencies_hz >= 500.0) & (result.frequencies_hz <= 2_000.0)
    assert np.median(result.magnitude_db[band]) == pytest.approx(
        20.0 * np.log10(0.5), abs=1.0
    )
    assert result.timing_reference_id == "right_cdt"
    assert result.timing_session_id == "synthetic-session"
    assert result.magnitude_valid_mask is not None
    assert result.magnitude_valid_mask.shape == result.frequencies_hz.shape
    assert result.magnitude_valid_mask.dtype == np.bool_
    assert np.count_nonzero(result.magnitude_valid_mask) > 0
    assert result.phase_valid_mask is not None
    assert np.array_equal(result.magnitude_valid_mask, result.phase_valid_mask)


def test_sweep_magnitude_mask_excludes_synthetic_comb_nulls() -> None:
    stimulus = sweep.build_sweep_stimulus(
        48_000,
        sweep_duration_seconds=1.0,
        start_frequency_hz=30.0,
        end_frequency_hz=18_000.0,
        sweep_level_dbfs=-18.0,
        marker_level_dbfs=-12.0,
        guard_seconds=0.2,
        tail_seconds=0.5,
    )
    system_ir = np.zeros(512, dtype=np.float64)
    system_ir[240] = 0.5
    system_ir[256] = -0.5
    reference_ir = np.zeros(512, dtype=np.float64)
    reference_ir[480] = 0.4
    sweep_capture = sweep.fftconvolve(stimulus.audio[:, 0], system_ir, mode="full")
    marker_capture = sweep.fftconvolve(stimulus.audio[:, 1], reference_ir, mode="full")
    recording = np.zeros(max(sweep_capture.size, marker_capture.size))
    recording[:sweep_capture.size] += sweep_capture
    recording[:marker_capture.size] += marker_capture

    result = sweep.analyze_sweep_recording(
        recording,
        stimulus,
        timing_reference_id="right_cdt",
        timing_session_id="comb-null-test",
        ir_gate_post_ms=100.0,
        ir_gate_fade_ms=10.0,
    )

    assert result.magnitude_valid_mask is not None
    null_index = int(np.argmin(np.abs(result.frequencies_hz - 3_000.0)))
    assert not result.magnitude_valid_mask[null_index]
    assert result.magnitude_valid_mask[int(np.argmin(np.abs(result.frequencies_hz - 1_000.0)))]


def test_direct_arrival_uses_first_wave_not_later_larger_peak() -> None:
    impulse = np.zeros(20_000, dtype=np.float64)
    impulse[4_800] = 0.1
    impulse[5_100] = 1.0
    onset, confidence_db, threshold_fraction = sweep._estimate_direct_arrival(
        impulse, 4_800, 48_000, search_window_ms=20.0
    )
    # The 1% local-peak floor crosses 0.01 between samples 4799 and 4800.
    assert onset == pytest.approx(4_799.1, abs=0.1)
    assert confidence_db == pytest.approx(20.0, abs=0.1)
    assert threshold_fraction == pytest.approx(0.1, abs=1e-6)


def test_direct_arrival_detects_weak_wave_before_much_stronger_reflection() -> None:
    impulse = np.zeros(20_000, dtype=np.float64)
    impulse[4_800] = 0.04
    impulse[5_100] = 1.0  # 28 dB stronger than the first direct wave.
    onset, confidence_db, threshold_fraction = sweep._estimate_direct_arrival(
        impulse, 4_800, 48_000, search_window_ms=20.0
    )
    assert onset == pytest.approx(4_799.25, abs=0.1)
    assert confidence_db > 10.0
    assert threshold_fraction == pytest.approx(0.25, abs=1e-6)


def test_direct_arrival_accepts_six_db_confidence_boundary() -> None:
    impulse = np.zeros(20_000, dtype=np.float64)
    impulse[4_800] = 10.0 ** (-34.0 / 20.0)
    impulse[5_100] = 1.0
    onset, confidence_db, threshold_fraction = sweep._estimate_direct_arrival(
        impulse, 4_800, 48_000, search_window_ms=20.0
    )
    expected_fraction = 10.0 ** (-6.0 / 20.0)
    assert onset == pytest.approx(4_799.5, abs=0.1)
    assert confidence_db == pytest.approx(6.0, abs=0.1)
    assert threshold_fraction == pytest.approx(expected_fraction, abs=1e-6)


def test_direct_arrival_rejects_below_six_db_confidence_boundary() -> None:
    impulse = np.zeros(20_000, dtype=np.float64)
    impulse[4_800] = 10.0 ** (-35.0 / 20.0)
    impulse[5_100] = 1.0
    with pytest.raises(ValueError, match="Недостаточная достоверность"):
        sweep._estimate_direct_arrival(
            impulse, 4_800, 48_000, search_window_ms=20.0
        )


def test_direct_arrival_threshold_is_raised_by_prearrival_noise() -> None:
    impulse = np.zeros(20_000, dtype=np.float64)
    rng = np.random.default_rng(20261204)
    impulse[2_880:3_840] = rng.normal(0.0, 0.01, 960)
    impulse[4_800] = 0.3
    impulse[5_100] = 1.0
    onset, confidence_db, threshold_fraction = sweep._estimate_direct_arrival(
        impulse, 4_800, 48_000, search_window_ms=20.0
    )
    assert 4_799.0 < onset < 4_800.0
    assert confidence_db > 6.0
    assert 0.01 < threshold_fraction < 0.5


def test_sweep_analysis_reports_direct_onset_and_peak_separately() -> None:
    stimulus = sweep.build_sweep_stimulus(
        48_000,
        sweep_duration_seconds=1.0,
        start_frequency_hz=30.0,
        end_frequency_hz=18_000.0,
        sweep_level_dbfs=-18.0,
        marker_level_dbfs=-12.0,
        guard_seconds=0.2,
        tail_seconds=0.5,
    )
    system_ir = np.zeros(512)
    system_ir[240] = 0.12
    system_ir[480] = 1.0  # Later reflection is stronger than the direct wave.
    reference_ir = np.zeros(512)
    reference_ir[480] = 0.4
    sweep_capture = sweep.fftconvolve(stimulus.audio[:, 0], system_ir, mode="full")
    marker_capture = sweep.fftconvolve(stimulus.audio[:, 1], reference_ir, mode="full")
    recording = np.zeros(max(sweep_capture.size, marker_capture.size))
    recording[:sweep_capture.size] += sweep_capture
    recording[:marker_capture.size] += marker_capture
    result = sweep.analyze_sweep_recording(
        recording,
        stimulus,
        timing_reference_id="right_cdt",
        timing_session_id="onset-test",
        ir_gate_post_ms=100.0,
        ir_gate_fade_ms=10.0,
    )
    assert result.arrival_delay_ms == pytest.approx(-5.168, abs=0.2)
    assert result.peak_arrival_delay_ms == pytest.approx(0.0, abs=0.1)
    assert result.arrival_onset_confidence_db > 0.0


def test_phase_interpolation_refuses_frequency_bins_below_noise_mask() -> None:
    analysis = _analysis(0.0)
    mask = np.ones(analysis.frequencies_hz.size, dtype=bool)
    mask[(analysis.frequencies_hz >= 900.0) & (analysis.frequencies_hz <= 1_100.0)] = False
    analysis = replace(analysis, phase_valid_mask=mask)
    with pytest.raises(ValueError, match="Фаза на 1000.0 Hz недостоверна"):
        sweep.phase_at_frequency(analysis, 1_000.0)


def test_phase_interpolation_refuses_invalid_magnitude_bins() -> None:
    analysis = _analysis(0.0)
    mask = np.ones(analysis.frequencies_hz.size, dtype=bool)
    mask[(analysis.frequencies_hz >= 900.0) & (analysis.frequencies_hz <= 1_100.0)] = False
    analysis = replace(analysis, magnitude_valid_mask=mask)

    with pytest.raises(ValueError, match="АЧХ на 1000.0 Hz недостоверна"):
        sweep.phase_at_frequency(analysis, 1_000.0)


def test_coherent_sum_refuses_invalid_phase_in_overlap_band() -> None:
    first = _analysis(0.0)
    second = _analysis(0.0)
    mask = np.ones(second.frequencies_hz.size, dtype=bool)
    mask[(second.frequencies_hz >= 900.0) & (second.frequencies_hz <= 1_100.0)] = False
    second = replace(second, phase_valid_mask=mask)
    with pytest.raises(ValueError, match="фаза Sweep"):
        sweep.coherent_sum_responses(
            {"first": first, "second": second},
            frequency_min_hz=500.0,
            frequency_max_hz=2_000.0,
            points=256,
        )


def test_sweep_analysis_and_sum_arrays_are_immutable() -> None:
    analysis = _analysis(0.0)
    with pytest.raises(ValueError):
        analysis.phase_rad[0] = 0.0
    summed = sweep.coherent_sum_responses(
        {"left": analysis, "right": _analysis(0.0)},
        frequency_min_hz=100.0,
        frequency_max_hz=10_000.0,
        points=128,
    )
    with pytest.raises(ValueError):
        summed.magnitude_db[0] = 0.0
