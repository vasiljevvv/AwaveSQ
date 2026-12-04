"""Numerical characterization tests for the migrated MMM core."""
import ast
from pathlib import Path

import numpy as np
import pytest

from awavesq.core.mmm import (
    analyze_mmm_recording,
    generate_periodic_pink_noise,
    reference_band_for_speaker,
    working_band_for_speaker,
)
from awavesq.domain.measurement import mmm_averaging_preset

ROOT = Path(__file__).resolve().parents[1]


def test_core_mmm_has_no_audio_device_or_ui_imports() -> None:
    source = (ROOT / "src" / "awavesq" / "core" / "mmm.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    forbidden = ("sounddevice", "pyaudio", "PySide", "PyQt", "matplotlib", "scipy.io")
    assert not [
        name for name in imported
        if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden)
    ]


def test_pink_noise_has_expected_peak_and_is_finite() -> None:
    signal = generate_periodic_pink_noise(48000, level_dbfs=-18.0)
    assert signal.shape == (65536,)
    assert np.isfinite(signal).all()
    assert abs(20.0 * np.log10(np.max(np.abs(signal))) + 18.0) < 0.05


def test_mmm_recovers_known_gain_and_normalizes_reference_band() -> None:
    rng = np.random.default_rng(20261203)
    reference = rng.normal(0.0, 0.1, 48000 * 2)
    measured = reference * 0.5
    frequencies, response, normalized, segments = analyze_mmm_recording(
        measured, reference, 48000, segment_length=4096, hop_length=2048
    )
    band = (frequencies >= 500.0) & (frequencies <= 1000.0)
    assert segments >= 2
    assert abs(float(np.median(response[band])) + 6.0206) < 0.15
    assert abs(float(np.median(normalized[band]))) < 1e-9


def test_mmm_hann_periodogram_recovers_frequency_dependent_fir_response() -> None:
    from scipy.signal import lfilter

    rng = np.random.default_rng(20261211)
    reference = rng.standard_normal(48_000 * 12)
    # Symmetric three-tap low-pass FIR: H(w) = cos(w/2)^2.
    measured = lfilter([0.25, 0.5, 0.25], [1.0], reference)
    frequencies, response, _, _ = analyze_mmm_recording(
        measured, reference, 48_000, segment_length=8_192,
        hop_length=4_096, reference_band_hz=(1_000.0, 2_000.0),
        window_type="hann",
    )
    band = (frequencies >= 500.0) & (frequencies <= 8_000.0)
    expected = 20.0 * np.log10(np.cos(np.pi * frequencies[band] / 48_000.0) ** 2)
    assert np.median(np.abs(response[band] - expected)) < 0.8


def test_mmm_frequency_axis_has_exact_one_forty_eighth_octave_spacing() -> None:
    rng = np.random.default_rng(99)
    reference = rng.normal(0.0, 0.1, 48000 * 2)
    frequencies, _, _, _ = analyze_mmm_recording(
        reference * 0.7, reference, 48000, segment_length=4096, hop_length=2048
    )
    np.testing.assert_allclose(
        frequencies[1:] / frequencies[:-1], 2 ** (1 / 48), rtol=1e-10, atol=1e-10
    )


def test_reference_band_for_speaker_uses_physical_driver_class() -> None:
    assert reference_band_for_speaker("wideband") == (500.0, 1_000.0)
    assert reference_band_for_speaker("fullrange") == (500.0, 1_000.0)
    assert reference_band_for_speaker("coaxial") == (500.0, 1_000.0)
    assert reference_band_for_speaker("midrange") == (150.0, 300.0)
    assert reference_band_for_speaker("midbass") == (150.0, 300.0)
    assert reference_band_for_speaker("subwoofer") == (30.0, 60.0)
    assert reference_band_for_speaker("tweeter") == (5_000.0, 10_000.0)



def test_reference_band_for_speaker_rejects_uuid_instead_of_guessing_wideband() -> None:
    with pytest.raises(ValueError, match="speaker_class"):
        reference_band_for_speaker("2f2f7d8b-6e9a-4c8f-a12b-3f0b2f6d1a90")


@pytest.mark.parametrize(
    ("speaker_class", "recommended_segments"),
    [
        ("wideband", 100),
        ("fullrange", 100),
        ("tweeter", 100),
        ("coaxial", 100),
        ("midrange", 80),
        ("midbass", 80),
        ("subwoofer", 50),
        ("sub", 50),
    ],
)
def test_mmm_averaging_presets_accept_vehicle_speaker_classes(
    speaker_class: str, recommended_segments: int
) -> None:
    assert mmm_averaging_preset(speaker_class).recommended_segments == recommended_segments


def test_mmm_rejects_non_finite_capture_samples() -> None:
    reference = np.ones(48000 * 2, dtype=float)
    measured = reference.copy()
    measured[100] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        analyze_mmm_recording(
            measured, reference, 48000, segment_length=4096, hop_length=2048
        )


def test_mmm_normalizes_subwoofer_shape_in_its_own_reference_band() -> None:
    rng = np.random.default_rng(20261202)
    reference = rng.normal(0.0, 0.1, 48000 * 3)
    measured = reference * (10.0 ** (-8.0 / 20.0))
    frequencies, response, normalized, segments = analyze_mmm_recording(
        measured, reference, 48000,
        segment_length=4096, hop_length=2048,
        reference_band_hz=(30.0, 60.0),
    )
    band = (frequencies >= 30.0) & (frequencies <= 60.0)
    assert segments >= 2
    assert np.count_nonzero(band) >= 3
    assert abs(float(np.median(response[band])) + 8.0) < 0.15
    assert abs(float(np.median(normalized[band]))) < 1e-9


def test_mmm_exactly_counts_one_hundred_averages() -> None:
    averages = 100
    required_samples = 65_536 + (averages - 1) * 4_096
    rng = np.random.default_rng(2026)
    reference = rng.normal(0.0, 0.1, required_samples)
    _, response, _, segments = analyze_mmm_recording(
        reference * 0.5, reference, 48000,
        segment_length=65_536, hop_length=4_096,
    )
    assert segments == averages
    assert np.isfinite(response).all()


def test_mmm_rejects_mismatched_capture_lengths() -> None:
    with pytest.raises(ValueError, match="разную длину"):
        analyze_mmm_recording(
            np.ones(8192), np.ones(8191), 48000,
            segment_length=4096, hop_length=2048,
        )


def test_mmm_rejects_invalid_reference_band() -> None:
    reference = np.random.default_rng(1).normal(size=48000)
    with pytest.raises(ValueError, match="опорная полоса"):
        analyze_mmm_recording(
            reference * 0.5, reference, 48000,
            segment_length=4096, hop_length=2048,
            reference_band_hz=(1000.0, 500.0),
        )


def test_mmm_rejects_non_integer_sample_rate_and_segment_lengths() -> None:
    signal = np.random.default_rng(42).normal(size=20_000)
    with pytest.raises(TypeError, match="sample_rate"):
        analyze_mmm_recording(signal, signal, 48_000.5, segment_length=4096, hop_length=2048)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="segment_length"):
        analyze_mmm_recording(signal, signal, 48_000, segment_length=4096.5, hop_length=2048)  # type: ignore[arg-type]



def test_pink_noise_respects_requested_duration_at_sample_rate() -> None:
    signal = generate_periodic_pink_noise(
        48_000, duration_seconds=0.5, level_dbfs=-12.0, seed=7
    )
    assert signal.size == 24_000
    assert np.isclose(signal.size / 48_000, 0.5)
    assert abs(20.0 * np.log10(np.max(np.abs(signal))) + 12.0) < 0.05


def test_pink_noise_duration_scales_sample_count_with_sample_rate() -> None:
    signal = generate_periodic_pink_noise(
        96_000, duration_seconds=65536 / 48_000
    )
    assert signal.size == 131_072
    assert np.isclose(signal.size / 96_000, 65536 / 48_000)


def test_pink_noise_rejects_non_finite_duration() -> None:
    with pytest.raises(ValueError, match="Длительность"):
        generate_periodic_pink_noise(48_000, duration_seconds=float("nan"))


@pytest.mark.parametrize("recording", [
    np.zeros((8192, 2), dtype=np.float32),
    np.zeros((2, 8192), dtype=np.float32),
])
def test_mmm_rejects_multichannel_recordings(recording) -> None:
    mono = np.zeros(8192, dtype=np.float32)
    with pytest.raises(ValueError, match="монофоническим"):
        analyze_mmm_recording(
            recording, mono, 48_000, segment_length=4096, hop_length=2048
        )


def test_mmm_accepts_single_channel_column_capture() -> None:
    mono = np.random.default_rng(42).normal(size=(8192, 1))
    result = analyze_mmm_recording(
        mono * 0.5, mono, 48_000, segment_length=4096, hop_length=2048
    )
    assert np.isfinite(result[1]).all()


@pytest.mark.parametrize("bad_signal", [
    np.ones(8192, dtype=bool),
    np.full(8192, "0.5"),
    np.ones(8192, dtype=np.complex128),
])
def test_mmm_rejects_non_real_capture_dtypes(bad_signal) -> None:
    mono = np.ones(8192, dtype=np.float64)
    with pytest.raises(TypeError, match="вещественные числовые"):
        analyze_mmm_recording(
            bad_signal, mono, 48_000, segment_length=4096, hop_length=2048
        )


@pytest.mark.parametrize("bad_value", [True, "0.5", None])
def test_pink_noise_rejects_non_numeric_duration_and_level(bad_value) -> None:
    with pytest.raises(TypeError, match="duration_seconds"):
        generate_periodic_pink_noise(48_000, duration_seconds=bad_value)
    with pytest.raises(TypeError, match="level_dbfs"):
        generate_periodic_pink_noise(48_000, level_dbfs=bad_value)


def test_mmm_rejects_boolean_reference_band_frequency() -> None:
    signal = np.random.default_rng(42).normal(size=20_000)
    with pytest.raises(TypeError, match="опорной полосы"):
        analyze_mmm_recording(
            signal * 0.5, signal, 48_000, segment_length=4096,
            hop_length=2048, reference_band_hz=(True, 1000.0),
        )


def test_mmm_rejects_spectral_overflow_in_finite_input() -> None:
    extreme = np.full(12_288, 1e160, dtype=np.float64)
    reference = np.random.default_rng(42).normal(size=12_288)
    with pytest.raises(ValueError, match="численное переполнение"):
        analyze_mmm_recording(
            extreme, reference, 48_000,
            segment_length=4096, hop_length=2048,
        )


def test_mmm_quality_reports_high_coherence_for_known_linear_path() -> None:
    from awavesq.core.mmm import analyze_mmm_quality

    rng = np.random.default_rng(20261204)
    reference = rng.normal(0.0, 0.1, 48_000 * 4)
    quality = analyze_mmm_quality(
        0.4 * reference, reference, 48_000, coherence_window_samples=8_192
    )
    band = (quality.frequencies_hz >= 100.0) & (quality.frequencies_hz <= 10_000.0)
    assert np.median(quality.temporal_coherence[band]) > 0.999
    assert quality.input_clipped_fraction == 0.0
    assert quality.reference_clipped_fraction == 0.0
    assert quality.fft_bin_spacing_hz == pytest.approx(48_000 / 8_192)


def test_mmm_quality_detects_capture_clipping() -> None:
    from awavesq.core.mmm import analyze_mmm_quality

    rng = np.random.default_rng(20261205)
    reference = rng.normal(0.0, 0.2, 48_000 * 2)
    measured = 0.5 * reference
    measured[100:120] = 1.0
    quality = analyze_mmm_quality(
        measured, reference, 48_000, coherence_window_samples=4_096
    )
    assert quality.input_clipped_fraction > 0.0
    assert quality.reference_clipped_fraction == 0.0


def test_mmm_quality_arrays_are_read_only() -> None:
    from awavesq.core.mmm import analyze_mmm_quality

    rng = np.random.default_rng(20261206)
    reference = rng.normal(0.0, 0.1, 48_000 * 2)
    quality = analyze_mmm_quality(
        0.5 * reference, reference, 48_000, coherence_window_samples=4_096
    )
    with pytest.raises(ValueError):
        quality.temporal_coherence[0] = 0.0
    with pytest.raises(ValueError):
        quality.coherence_valid_mask[0] = False


def test_mmm_keeps_unexcited_frequency_bins_invalid() -> None:
    rng = np.random.default_rng(20261207)
    spectrum = np.fft.rfft(rng.standard_normal(4_096))
    frequencies = np.fft.rfftfreq(4_096, 1.0 / 48_000)
    spectrum[frequencies > 500.0] = 0.0
    loop = np.fft.irfft(spectrum, n=4_096)
    reference = np.tile(loop, 4)
    measured = 0.5 * reference
    axis, response, normalized, _ = analyze_mmm_recording(
        measured, reference, 48_000,
        segment_length=4_096, hop_length=4_096,
        reference_band_hz=(100.0, 300.0),
    )
    unexcited = axis > 1_000.0
    assert np.count_nonzero(unexcited) > 0
    assert np.isnan(response[unexcited]).all()
    assert np.isnan(normalized[unexcited]).all()


def test_mmm_marks_microphone_energy_floor_invalid_even_with_reference_excitation() -> None:
    rng = np.random.default_rng(20261210)
    reference = rng.standard_normal(4_096)
    spectrum = np.fft.rfft(reference)
    frequencies = np.fft.rfftfreq(reference.size, 1.0 / 48_000)
    spectrum[frequencies > 500.0] = 0.0
    low_passed = np.fft.irfft(spectrum, n=reference.size)
    reference_capture = np.tile(reference, 4)
    measured_capture = np.tile(low_passed, 4)
    axis, response, normalized, _ = analyze_mmm_recording(
        measured_capture,
        reference_capture,
        48_000,
        segment_length=4_096,
        hop_length=4_096,
        reference_band_hz=(100.0, 300.0),
    )
    microphone_silent = axis > 1_000.0
    assert np.count_nonzero(microphone_silent) > 0
    assert np.isnan(response[microphone_silent]).all()
    assert np.isnan(normalized[microphone_silent]).all()



def test_mmm_quality_marks_unexcited_frequency_bands_invalid() -> None:
    from awavesq.core.mmm import analyze_mmm_quality

    rng = np.random.default_rng(20261212)
    reference = rng.standard_normal(8_192)
    spectrum = np.fft.rfft(reference)
    frequencies = np.fft.rfftfreq(reference.size, 1.0 / 48_000)
    spectrum[frequencies > 2_000.0] = 0.0
    reference = np.tile(np.fft.irfft(spectrum, n=8_192), 4)
    measured = 0.5 * reference
    quality = analyze_mmm_quality(
        measured, reference, 48_000, coherence_window_samples=4_096
    )
    assert quality.coherence_valid_mask.shape == quality.temporal_coherence.shape
    assert np.array_equal(
        quality.coherence_valid_mask, np.isfinite(quality.temporal_coherence)
    )
    assert np.all(quality.frequencies_hz[quality.coherence_valid_mask] <= 2_100.0)
    assert not quality.coherence_valid_mask[quality.frequencies_hz > 3_000.0].any()


def test_mmm_quality_with_silent_reference_has_no_valid_coherence() -> None:
    from awavesq.core.mmm import analyze_mmm_quality

    silence = np.zeros(48_000 * 2, dtype=np.float64)
    quality = analyze_mmm_quality(
        silence, silence, 48_000, coherence_window_samples=4_096
    )
    assert quality.frequencies_hz.size == 0
    assert quality.temporal_coherence.size == 0
    assert quality.coherence_valid_mask.size == 0



def test_periodic_mmm_stimulus_has_pink_noise_power_slope() -> None:
    sample_rate = 48_000
    signal = generate_periodic_pink_noise(
        sample_rate,
        duration_seconds=131_072 / sample_rate,
        level_dbfs=-12.0,
        seed=20261204,
    )
    spectrum = np.fft.rfft(signal.astype(np.float64))
    power = np.abs(spectrum) ** 2
    frequencies = np.fft.rfftfreq(signal.size, 1.0 / sample_rate)
    octave_centers = np.array([125.0, 250.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0])
    octave_power = []
    for center in octave_centers:
        band = (
            (frequencies >= center / np.sqrt(2.0))
            & (frequencies < center * np.sqrt(2.0))
        )
        octave_power.append(float(np.mean(power[band])))
    slope_db_per_octave = float(
        np.polyfit(np.log2(octave_centers), 10.0 * np.log10(octave_power), 1)[0]
    )
    assert slope_db_per_octave == pytest.approx(-3.0103, abs=0.25)



def test_effective_mmm_averages_accounts_for_hann_overlap() -> None:
    from awavesq.core.mmm import estimate_effective_averages

    independent = estimate_effective_averages(10, 4096, 4096)
    overlapped = estimate_effective_averages(10, 65_536, 4096)
    assert independent == pytest.approx(10.0)
    assert 1.0 < overlapped < 10.0


def test_effective_mmm_averages_rejects_invalid_hop() -> None:
    from awavesq.core.mmm import estimate_effective_averages

    with pytest.raises(ValueError, match="cannot exceed"):
        estimate_effective_averages(4, 1024, 2048)


def test_periodic_mmm_defaults_to_rectangular_window() -> None:
    from awavesq.core.mmm import analyze_mmm_recording

    sample_rate = 48_000
    period = generate_periodic_pink_noise(sample_rate, 65_536 / sample_rate)
    reference = np.tile(period, 4)
    measured = 0.5 * reference
    _, raw_response, normalized_response, segments = analyze_mmm_recording(
        measured, reference, sample_rate, segment_length=65_536, hop_length=65_536
    )
    assert segments == 4
    # Constant gain is present in the raw transfer, then removed by shape normalization.
    assert np.nanmedian(raw_response) == pytest.approx(-6.0206, abs=0.15)
    assert np.nanmedian(normalized_response) == pytest.approx(0.0, abs=0.15)


def test_mmm_settings_use_rectangular_window_by_default() -> None:
    from awavesq.domain.measurement import MmmSettings

    assert MmmSettings().window_type == "rectangular"
    with pytest.raises(ValueError, match="window_type"):
        MmmSettings(window_type="blackman")

@pytest.mark.parametrize(
    ("speaker_class", "hpf_hz", "lpf_hz", "expected"),
    [
        ("fullrange", None, None, (100.0, 20_000.0)),
        ("tweeter", 3_000.0, None, (5_000.0, 20_000.0)),
        ("midbass", 70.0, 400.0, (87.5, 320.0)),
        ("subwoofer", 20.0, 70.0, (25.0, 56.0)),
    ],
)
def test_mmm_working_band_respects_speaker_class_and_acoustic_crossovers(
    speaker_class: str,
    hpf_hz: float | None,
    lpf_hz: float | None,
    expected: tuple[float, float],
) -> None:
    assert working_band_for_speaker(
        speaker_class, 48_000, hpf_hz, lpf_hz
    ) == pytest.approx(expected)


def test_mmm_working_band_rejects_unmeasurable_tweeter_at_low_sample_rate() -> None:
    with pytest.raises(ValueError, match="working band"):
        working_band_for_speaker("tweeter", 8_000)


def test_mmm_working_band_rejects_crossovers_without_passband() -> None:
    with pytest.raises(ValueError, match="does not fit"):
        working_band_for_speaker("midbass", 48_000, 500.0, 300.0)

