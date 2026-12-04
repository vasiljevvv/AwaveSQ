"""Pure MMM signal generation and response analysis.

This module is migrated from legacy commit fc2cb15a9acb2e4042d4faf5aeba28998ffe6782.
Numerical behavior is intentionally preserved; hardware capture and file I/O remain
outside the core.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from .calibration import CalibrationCurve


@dataclass(frozen=True)
class MmmResult:
    frequencies_hz: np.ndarray
    raw_response_db: np.ndarray
    calibrated_response_db: np.ndarray
    normalized_response_db: np.ndarray
    input_recording: np.ndarray
    output_reference: np.ndarray
    sample_rate: int
    duration_seconds: float
    segments_averaged: int
    output_peak: float
    input_peak: float
    input_rms: float
    callback_warnings: tuple[str, ...]
    normalization_band_hz: tuple[float, float] = (500.0, 1000.0)


def reference_band_for_speaker(speaker_class: str | None) -> tuple[float, float]:
    """Choose an MMM normalization band from a physical driver class, not its UUID."""
    key = str(speaker_class or "").strip().lower()
    if key in ("midrange", "midbass"):
        return (150.0, 300.0)
    if key in ("sub", "subwoofer"):
        return (30.0, 60.0)
    if key == "tweeter":
        return (5_000.0, 10_000.0)
    if key in ("", "wideband", "fullrange", "coaxial"):
        return (500.0, 1_000.0)
    raise ValueError(
        "speaker_class must be wideband, fullrange, tweeter, midrange, "
        "midbass, coaxial, subwoofer or sub."
    )


def working_band_for_speaker(
    speaker_class: str | None,
    sample_rate_hz: int,
    acoustic_hpf_hz: float | None = None,
    acoustic_lpf_hz: float | None = None,
) -> tuple[float, float]:
    """Choose an SNR-check band inside the selected driver's expected passband."""
    key = str(speaker_class or "").strip().lower()
    default_bands = {
        "": (100.0, 20_000.0),
        "wideband": (100.0, 20_000.0),
        "fullrange": (100.0, 20_000.0),
        "coaxial": (100.0, 20_000.0),
        "tweeter": (5_000.0, 20_000.0),
        "midrange": (60.0, 500.0),
        "midbass": (60.0, 500.0),
        "sub": (20.0, 100.0),
        "subwoofer": (20.0, 100.0),
    }
    try:
        low_hz, high_hz = default_bands[key]
    except KeyError as error:
        raise ValueError(
            "speaker_class must be wideband, fullrange, tweeter, midrange, "
            "midbass, coaxial, subwoofer or sub."
        ) from error
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int) or sample_rate_hz < 8_000:
        raise ValueError("MMM working-band sample rate must be at least 8000 Hz.")
    nyquist_hz = sample_rate_hz / 2.0
    high_hz = min(high_hz, nyquist_hz)
    for name, value in (
        ("acoustic_hpf_hz", acoustic_hpf_hz),
        ("acoustic_lpf_hz", acoustic_lpf_hz),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError(f"{name} must be a positive finite frequency when supplied.")
    if acoustic_hpf_hz is not None:
        low_hz = max(low_hz, float(acoustic_hpf_hz) * 1.25)
    if acoustic_lpf_hz is not None:
        high_hz = min(high_hz, float(acoustic_lpf_hz) * 0.8)
    if low_hz >= high_hz:
        raise ValueError(
            "The selected MMM working band does not fit the configured acoustic passband."
        )
    return (float(low_hz), float(high_hz))


def generate_periodic_pink_noise(
    sample_rate: int,
    duration_seconds: float = 65536 / 48000,
    level_dbfs: float = -12.0,
    seed: int = 20261202,
) -> np.ndarray:
    """Create a periodic pink-noise loop of the requested duration and peak level."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
        raise TypeError("sample_rate must be an integer.")
    if sample_rate < 8000:
        raise ValueError("Частота дискретизации должна быть не ниже 8 кГц.")
    if isinstance(duration_seconds, (bool, np.bool_)) or not isinstance(duration_seconds, (Real, np.integer, np.floating)):
        raise TypeError("duration_seconds must be a real numeric value.")
    if not np.isfinite(duration_seconds) or not 0 < duration_seconds <= 60.0:
        raise ValueError("Длительность розового шума должна быть в диапазоне (0; 60] секунд.")
    if isinstance(level_dbfs, (bool, np.bool_)) or not isinstance(level_dbfs, (Real, np.integer, np.floating)):
        raise TypeError("level_dbfs must be a real numeric value.")
    if not np.isfinite(level_dbfs) or not -30.0 <= level_dbfs <= -0.1:
        raise ValueError("Пиковый уровень шума должен быть от -30 до -0,1 dBFS.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer.")
    count = int(round(sample_rate * duration_seconds))
    if count < 1024 or count > 10_000_000:
        raise ValueError("Длительность создаёт неподдерживаемое количество отсчётов.")
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.standard_normal(count))
    frequencies = np.fft.rfftfreq(count, 1.0 / sample_rate)
    weights = np.zeros_like(frequencies)
    weights[1:] = 1.0 / np.sqrt(frequencies[1:])
    spectrum *= weights
    noise = np.fft.irfft(spectrum, n=count)
    noise -= np.mean(noise)
    peak = float(np.max(np.abs(noise)))
    if peak <= 0 or not np.isfinite(peak):
        raise RuntimeError("Не удалось сформировать тестовый сигнал.")
    noise *= (10.0 ** (level_dbfs / 20.0)) / peak
    return np.asarray(noise, dtype=np.float32)


def _as_mono_signal(values: np.ndarray, name: str) -> np.ndarray:
    """Accept mono vectors or N×1 captures; never flatten interleaved channels."""
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise TypeError(f"{name} должен содержать вещественные числовые отсчёты.")
    signal = np.asarray(raw, dtype=np.float64)
    if signal.ndim == 2 and signal.shape[1] == 1:
        signal = signal[:, 0]
    if signal.ndim != 1:
        raise ValueError(f"{name} должен быть монофоническим одномерным сигналом.")
    return signal


def estimate_effective_averages(
    segment_count: int,
    segment_length: int,
    hop_length: int,
    window_type: str = "hann",
) -> float:
    """Estimate independent Welch averages after accounting for window overlap.

    For the selected window and stationary Gaussian input, adjacent periodogram
    correlation is approximated by the squared normalized overlap of windows.
    This approximation is not a confidence metric for moving-microphone periodic MMM.
    The estimate is bounded to [1, segment_count] and is diagnostic, not a
    confidence interval or a guarantee for non-stationary moving-mic MMM.
    """
    for name, value in (("segment_count", segment_count), ("segment_length", segment_length), ("hop_length", hop_length)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer.")
        if value < 1:
            raise ValueError(f"{name} must be positive.")
    if hop_length > segment_length:
        raise ValueError("hop_length cannot exceed segment_length.")
    if window_type not in ("hann", "rectangular"):
        raise ValueError("window_type must be 'hann' or 'rectangular'.")
    if segment_count == 1:
        return 1.0
    window = (
        np.hanning(segment_length).astype(np.float64, copy=False)
        if window_type == "hann"
        else np.ones(segment_length, dtype=np.float64)
    )
    energy = float(np.dot(window, window))
    if energy <= 0.0:
        raise ValueError("Window energy must be positive.")
    denominator = 1.0
    for lag in range(1, segment_count):
        shift = lag * hop_length
        if shift >= segment_length:
            break
        correlation = float(np.dot(window[:-shift], window[shift:]) / energy)
        denominator += 2.0 * (1.0 - lag / segment_count) * correlation**2
    return float(np.clip(segment_count / denominator, 1.0, float(segment_count)))


def analyze_mmm_recording(
    input_signal: np.ndarray,
    output_reference: np.ndarray,
    sample_rate: int,
    calibration: CalibrationCurve | None = None,
    segment_length: int = 65536,
    hop_length: int = 4096,
    reference_band_hz: tuple[float, float] = (500.0, 1000.0),
    window_type: str = "rectangular",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Estimate spatially averaged magnitude response from paired input/output blocks.

    This is a power-spectrum ratio. It is magnitude-only and intentionally does
    not calculate phase, impulse response or arrival time.
    """
    incoming = _as_mono_signal(input_signal, "Измерительная запись")
    outgoing = _as_mono_signal(output_reference, "Опорная запись")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
        raise TypeError("sample_rate must be an integer.")
    if sample_rate < 8000:
        raise ValueError("Частота дискретизации должна быть не ниже 8 кГц.")
    if isinstance(segment_length, bool) or not isinstance(segment_length, (int, np.integer)):
        raise TypeError("segment_length must be an integer.")
    if isinstance(hop_length, bool) or not isinstance(hop_length, (int, np.integer)):
        raise TypeError("hop_length must be an integer.")
    if incoming.size != outgoing.size:
        raise ValueError("Входная запись и опорный сигнал имеют разную длину.")
    if incoming.size < segment_length:
        raise ValueError("Запись слишком короткая для спектрального анализа.")
    if not (np.all(np.isfinite(incoming)) and np.all(np.isfinite(outgoing))):
        raise ValueError("Запись содержит NaN или бесконечные значения; измерение недействительно.")
    if segment_length < 1024 or hop_length < 1 or hop_length > segment_length:
        raise ValueError("Некорректные параметры спектрального усреднения.")

    if window_type not in ("rectangular", "hann"):
        raise ValueError("window_type must be 'rectangular' or 'hann'.")
    # Rectangular is the reference MMM method for a periodic pink-noise
    # stimulus whose period equals segment_length. Hann remains available
    # for asynchronous/non-periodic captures where leakage control is needed.
    window = (
        np.ones(segment_length, dtype=np.float64)
        if window_type == "rectangular"
        else np.hanning(segment_length).astype(np.float64, copy=False)
    )
    scale = float(np.sum(window ** 2))
    input_power = None
    output_power = None
    segments = 0
    for start in range(0, incoming.size - segment_length + 1, hop_length):
        x = incoming[start:start + segment_length]
        y = outgoing[start:start + segment_length]
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            continue
        # Overflow is checked explicitly after averaging below; suppress
        # only the expected NumPy warning so invalid spectra fail cleanly.
        with np.errstate(over="ignore", invalid="ignore"):
            px = np.abs(np.fft.rfft(x * window)) ** 2 / scale
            py = np.abs(np.fft.rfft(y * window)) ** 2 / scale
        input_power = px if input_power is None else input_power + px
        output_power = py if output_power is None else output_power + py
        segments += 1

    if segments < 2 or input_power is None or output_power is None:
        raise ValueError("Недостаточно пригодных спектральных сегментов для MMM.")
    input_power /= segments
    output_power /= segments
    if not (np.all(np.isfinite(input_power)) and np.all(np.isfinite(output_power))):
        raise ValueError("Спектральное усреднение MMM вызвало численное переполнение.")
    fft_frequencies = np.fft.rfftfreq(segment_length, 1.0 / sample_rate)

    # REW RTA 1/48-octave frequency resolution. Average power inside each
    # logarithmic band; if a narrow low-frequency band contains no FFT bin,
    # use its nearest FFT bin rather than inventing/interpolating energy.
    centers = 1000.0 * (2.0 ** (np.arange(-300, 240, dtype=float) / 48.0))
    centers = centers[(centers >= max(20.0, fft_frequencies[1])) &
                      (centers <= min(20000.0, sample_rate / 2.0))]
    band_input = np.empty(centers.size, dtype=float)
    band_output = np.empty(centers.size, dtype=float)
    half_ratio = 2.0 ** (1.0 / 96.0)
    for index, center in enumerate(centers):
        mask = (fft_frequencies >= center / half_ratio) & (fft_frequencies < center * half_ratio)
        if np.any(mask):
            band_input[index] = float(np.mean(input_power[mask]))
            band_output[index] = float(np.mean(output_power[mask]))
        else:
            nearest = int(np.argmin(np.abs(fft_frequencies - center)))
            band_input[index] = input_power[nearest]
            band_output[index] = output_power[nearest]
    frequencies = centers
    # A bin is usable only when both the reference excitation and the
    # measured microphone signal contain meaningful energy. Without the
    # second condition, a silent/underflowed input bin becomes an artificial
    # extreme cut (because the ratio is floored at 1e-30).
    valid = (
        (band_output > np.max(band_output) * 1e-8)
        & (band_input > np.max(band_input) * 1e-8)
    )
    response = np.full_like(frequencies, np.nan, dtype=float)
    response[valid] = 10.0 * np.log10(
        np.maximum(band_input[valid], 1e-30) / band_output[valid]
    )
    finite = np.isfinite(response)
    if np.count_nonzero(finite) < 10:
        raise ValueError("Недостаточная энергия тестового сигнала для расчёта АЧХ.")
    # Keep bins below the reference-noise floor invalid. Interpolating these
    # bins would manufacture plausible-looking data and let AutoEQ optimize it.
    calibrated = response.copy()
    if calibration is not None:
        calibrated += calibration.correction_at(frequencies)
    try:
        reference_values = tuple(reference_band_hz)
    except TypeError as exc:
        raise TypeError("Опорная полоса должна быть парой вещественных частот.") from exc
    if len(reference_values) != 2:
        raise ValueError("Опорная полоса должна содержать две частоты.")
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (Real, np.integer, np.floating)) for value in reference_values):
        raise TypeError("Частоты опорной полосы должны быть вещественными числами.")
    reference_low, reference_high = map(float, reference_values)
    if not (np.isfinite(reference_low) and np.isfinite(reference_high)
            and 0 < reference_low < reference_high):
        raise ValueError("Некорректная опорная полоса нормировки MMM.")
    reference_mask = (
        (frequencies >= reference_low) & (frequencies <= reference_high)
        & np.isfinite(calibrated)
    )
    if np.count_nonzero(reference_mask) < 3:
        raise ValueError(
            f"В опорной полосе {reference_low:.0f}–{reference_high:.0f} Hz "
            "недостаточно точек для нормировки MMM."
        )
    reference_level = float(np.median(calibrated[reference_mask]))
    normalized = calibrated - reference_level
    return frequencies, response, normalized, segments


@dataclass(frozen=True)
class MmmQualityMetrics:
    """Capture-quality diagnostics; coherence is diagnostic, not a spatial EQ gate."""

    frequencies_hz: np.ndarray
    temporal_coherence: np.ndarray
    coherence_valid_mask: np.ndarray
    input_clipped_fraction: float
    reference_clipped_fraction: float
    fft_bin_spacing_hz: float
    coherence_window_samples: int


def analyze_mmm_quality(
    input_signal: np.ndarray,
    output_reference: np.ndarray,
    sample_rate: int,
    *,
    coherence_window_samples: int = 16_384,
    hop_length: int | None = None,
    full_scale_threshold: float = 0.999,
) -> MmmQualityMetrics:
    """Estimate temporal input/reference coherence and capture clipping.

    Coherence is calculated from short-time cross/auto spectra. In moving-
    microphone measurements it is only a local temporal diagnostic: movement
    and spatial variation can lower it even when the capture is not defective.
    It must not be interpreted as inter-position coherence or used alone to
    reject a spatially averaged MMM response.
    """
    incoming = _as_mono_signal(input_signal, "Измерительная запись")
    outgoing = _as_mono_signal(output_reference, "Опорная запись")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
        raise TypeError("sample_rate must be an integer.")
    if sample_rate < 8_000:
        raise ValueError("Частота дискретизации должна быть не ниже 8 кГц.")
    if incoming.size != outgoing.size:
        raise ValueError("Входная запись и опорный сигнал имеют разную длину.")
    if incoming.size < 2_048:
        raise ValueError("Запись слишком короткая для оценки качества MMM.")
    if not (np.all(np.isfinite(incoming)) and np.all(np.isfinite(outgoing))):
        raise ValueError("Запись содержит NaN или бесконечные значения.")
    if isinstance(coherence_window_samples, bool) or not isinstance(coherence_window_samples, (int, np.integer)):
        raise TypeError("coherence_window_samples must be an integer.")
    if coherence_window_samples < 1_024 or coherence_window_samples > incoming.size:
        raise ValueError("Размер окна когерентности должен быть от 1024 до длины записи.")
    if hop_length is None:
        hop_length = coherence_window_samples // 2
    if isinstance(hop_length, bool) or not isinstance(hop_length, (int, np.integer)):
        raise TypeError("hop_length must be an integer.")
    if not 1 <= hop_length <= coherence_window_samples:
        raise ValueError("Шаг окна когерентности должен быть в диапазоне 1..window.")
    if isinstance(full_scale_threshold, bool) or not isinstance(full_scale_threshold, (Real, np.integer, np.floating)):
        raise TypeError("full_scale_threshold must be a real numeric value.")
    if not np.isfinite(full_scale_threshold) or not 0.5 <= full_scale_threshold <= 1.0:
        raise ValueError("Порог клиппинга должен быть в диапазоне 0.5..1.0.")

    input_clip = float(np.mean(np.abs(incoming) >= full_scale_threshold))
    reference_clip = float(np.mean(np.abs(outgoing) >= full_scale_threshold))
    window = np.hanning(int(coherence_window_samples))
    sum_cross = np.zeros(coherence_window_samples // 2 + 1, dtype=np.complex128)
    sum_input = np.zeros(sum_cross.size, dtype=np.float64)
    sum_reference = np.zeros(sum_cross.size, dtype=np.float64)
    count = 0
    for start in range(0, incoming.size - coherence_window_samples + 1, int(hop_length)):
        x = np.fft.rfft(incoming[start:start + coherence_window_samples] * window)
        y = np.fft.rfft(outgoing[start:start + coherence_window_samples] * window)
        sum_cross += x * np.conjugate(y)
        sum_input += np.abs(x) ** 2
        sum_reference += np.abs(y) ** 2
        count += 1
    if count < 2:
        raise ValueError("Для оценки когерентности требуется минимум два временных окна.")
    denominator = sum_input * sum_reference
    coherence = np.zeros_like(sum_input)
    valid = denominator > np.finfo(float).tiny
    coherence[valid] = np.clip(np.abs(sum_cross[valid]) ** 2 / denominator[valid], 0.0, 1.0)
    fft_frequencies = np.fft.rfftfreq(int(coherence_window_samples), 1.0 / sample_rate)
    centers = 1000.0 * (2.0 ** (np.arange(-300, 240, dtype=float) / 48.0))
    band_width_ratio = 2.0 ** (1.0 / 96.0) - 2.0 ** (-1.0 / 96.0)
    # A coherence estimate is only emitted when at least one FFT bin can
    # occupy the corresponding 1/48-octave band. Merely having a bin below
    # the centre frequency is not sufficient to resolve such a narrow band.
    minimum_resolvable_hz = (sample_rate / coherence_window_samples) / band_width_ratio
    centers = centers[(centers >= max(20.0, minimum_resolvable_hz)) &
                      (centers <= min(20_000.0, sample_rate / 2.0))]
    # A finite coherence number is meaningful only where both channels carry
    # measurable energy. Do not turn zero-energy FFT bins into a valid zero.
    input_energy_valid = sum_input > np.max(sum_input) * 1e-8
    reference_energy_valid = sum_reference > np.max(sum_reference) * 1e-8
    denominator_valid = (
        valid
        & input_energy_valid
        & reference_energy_valid
        & (denominator > np.max(denominator) * 1e-8)
    )
    coherence = np.full(sum_input.shape, np.nan, dtype=np.float64)
    coherence[denominator_valid] = np.clip(
        np.abs(sum_cross[denominator_valid]) ** 2 / denominator[denominator_valid],
        0.0,
        1.0,
    )
    centers_list: list[float] = []
    coherence_list: list[float] = []
    half_ratio = 2.0 ** (1.0 / 96.0)
    for center in centers:
        band = (
            (fft_frequencies >= center / half_ratio)
            & (fft_frequencies < center * half_ratio)
            & denominator_valid
        )
        if np.any(band):
            centers_list.append(float(center))
            coherence_list.append(float(np.mean(coherence[band])))
    centers = np.asarray(centers_list, dtype=np.float64)
    coherence_bands = np.asarray(coherence_list, dtype=np.float64)
    coherence_valid = np.isfinite(coherence_bands)
    centers.setflags(write=False)
    coherence_bands.setflags(write=False)
    coherence_valid.setflags(write=False)
    return MmmQualityMetrics(
        frequencies_hz=centers,
        temporal_coherence=coherence_bands,
        coherence_valid_mask=coherence_valid,
        input_clipped_fraction=input_clip,
        reference_clipped_fraction=reference_clip,
        fft_bin_spacing_hz=float(sample_rate / coherence_window_samples),
        coherence_window_samples=int(coherence_window_samples),
    )
