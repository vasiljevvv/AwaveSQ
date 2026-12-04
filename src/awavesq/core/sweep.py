"""Pure Sweep stimulus, signal analysis, phase and response-summing algorithms.

Migrated from the legacy implementation as a characterized baseline. This module
contains no audio-device access, UI or project-file I/O.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from numbers import Real

import numpy as np
from scipy.signal import fftconvolve, resample_poly


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Real, np.integer, np.floating)
    ):
        raise TypeError(f"{name} должен быть вещественным числом.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} должен быть конечным числом.")
    return result



@dataclass(frozen=True)
class SweepStimulus:
    audio: np.ndarray
    sweep: np.ndarray
    inverse_sweep: np.ndarray
    reference_marker: np.ndarray
    sample_rate: int
    sweep_start_sample: int
    marker_start_sample: int
    marker_end_sample: int
    sweep_channel: int
    reference_channel: int = 1


@dataclass(frozen=True)
class TimingMarkers:
    first_sample: int
    second_sample: int
    expected_separation_samples: int
    observed_separation_samples: int
    drift_ppm: float
    correlation_first: float
    correlation_second: float

    def __post_init__(self) -> None:
        indices = (
            self.first_sample, self.second_sample,
            self.expected_separation_samples, self.observed_separation_samples,
        )
        if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in indices):
            raise TypeError("Timing marker positions and separations must be integers.")
        if self.first_sample < 0 or self.second_sample <= self.first_sample:
            raise ValueError("Timing marker positions must be ordered and non-negative.")
        if self.expected_separation_samples <= 0 or self.observed_separation_samples <= 0:
            raise ValueError("Timing marker separations must be positive.")
        if self.second_sample - self.first_sample != self.observed_separation_samples:
            raise ValueError("Observed marker separation does not match marker positions.")
        numeric = (self.drift_ppm, self.correlation_first, self.correlation_second)
        if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (Real, np.integer, np.floating)) for value in numeric):
            raise TypeError("Timing marker drift and correlations must be real numbers.")
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("Timing marker drift and correlations must be finite.")
        expected_drift = (self.observed_separation_samples / self.expected_separation_samples - 1.0) * 1_000_000.0
        if not math.isclose(float(self.drift_ppm), expected_drift, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError("Timing marker drift does not match the observed separation.")
        if not (0.0 <= self.correlation_first <= 1.0 + 1e-9
                and 0.0 <= self.correlation_second <= 1.0 + 1e-9):
            raise ValueError("Timing marker normalized correlations must be within 0..1.")


def unwrap_phase_valid_segments(
    wrapped_phase_rad: np.ndarray,
    phase_valid_mask: np.ndarray,
) -> np.ndarray:
    """Unwrap each contiguous valid phase region independently.

    Low-SNR bins have arbitrary phase. Allowing them to participate in a global
    unwrap can shift the 2π branch of every later valid region.
    """
    phase = np.asarray(wrapped_phase_rad, dtype=np.float64)
    raw_mask = np.asarray(phase_valid_mask)
    if phase.ndim != 1 or raw_mask.shape != phase.shape:
        raise ValueError("Phase and validity mask must be matching 1D arrays.")
    if raw_mask.dtype.kind != "b":
        raise TypeError("Sweep phase validity mask must be boolean.")
    if not np.all(np.isfinite(phase)):
        raise ValueError("Wrapped phase must contain only finite values.")

    result = np.array(phase, copy=True)
    valid_indices = np.flatnonzero(raw_mask)
    if valid_indices.size == 0:
        result.setflags(write=False)
        return result
    split_points = np.flatnonzero(np.diff(valid_indices) > 1) + 1
    for segment in np.split(valid_indices, split_points):
        if segment.size:
            start, end = int(segment[0]), int(segment[-1]) + 1
            result[start:end] = np.unwrap(phase[start:end])
    result.setflags(write=False)
    return result


def derive_group_delay_valid_mask(
    frequencies_hz: np.ndarray,
    group_delay_ms: np.ndarray,
    *,
    phase_valid_mask: np.ndarray | None = None,
    candidate_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return bins with finite group delay and a fully valid phase derivative stencil."""
    raw_frequencies = np.asarray(frequencies_hz)
    raw_group_delay = np.asarray(group_delay_ms)
    if raw_frequencies.dtype.kind not in "iuf":
        raise TypeError("Frequency values must be real numeric values.")
    if raw_group_delay.dtype.kind not in "iuf":
        raise TypeError("Group-delay values must be real numeric values.")
    frequencies = np.asarray(raw_frequencies, dtype=np.float64)
    group_delay = np.asarray(raw_group_delay, dtype=np.float64)
    if frequencies.ndim != 1 or group_delay.shape != frequencies.shape:
        raise ValueError("Group delay and frequency arrays must be matching 1D arrays.")

    if candidate_mask is None:
        valid = np.ones(frequencies.shape, dtype=bool)
    else:
        raw_candidate = np.asarray(candidate_mask)
        if raw_candidate.dtype.kind != "b":
            raise TypeError("Group-delay validity mask must be boolean.")
        if raw_candidate.shape != frequencies.shape:
            raise ValueError("Group-delay validity mask must match the frequency axis.")
        valid = np.array(raw_candidate, dtype=bool, copy=True)

    if phase_valid_mask is not None:
        raw_phase = np.asarray(phase_valid_mask)
        if raw_phase.dtype.kind != "b":
            raise TypeError("Sweep phase validity mask must be boolean.")
        if raw_phase.shape != frequencies.shape:
            raise ValueError("Sweep phase validity mask must match the frequency axis.")
        phase_valid = np.array(raw_phase, dtype=bool, copy=True)
        derivative_support = phase_valid.copy()
        if phase_valid.size < 2:
            derivative_support[:] = False
        else:
            derivative_support[0] &= phase_valid[1]
            derivative_support[-1] &= phase_valid[-2]
            if phase_valid.size > 2:
                derivative_support[1:-1] &= phase_valid[:-2] & phase_valid[2:]
        valid &= derivative_support

    valid &= np.isfinite(frequencies) & (frequencies > 0.0)
    valid &= np.isfinite(group_delay)
    valid.setflags(write=False)
    return valid


@dataclass(frozen=True)
class SweepAnalysis:
    frequencies_hz: np.ndarray
    magnitude_db: np.ndarray
    phase_rad: np.ndarray
    group_delay_ms: np.ndarray
    impulse_response: np.ndarray
    impulse_time_seconds: np.ndarray
    arrival_delay_ms: float
    clock_drift_ppm: float
    timing_markers: TimingMarkers
    timing_reference_id: str | None = None
    timing_session_id: str | None = None
    arrival_onset_confidence_db: float = 0.0
    peak_arrival_delay_ms: float | None = None
    phase_valid_mask: np.ndarray | None = None
    magnitude_valid_mask: np.ndarray | None = None
    calibration_source: str | None = None
    group_delay_valid_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        # Preserve source dtypes and defer validation to the analysis
        # operations. This keeps malformed test/import data inspectable while
        # still preventing callers from mutating a completed result.
        array_names = (
            "frequencies_hz", "magnitude_db", "phase_rad", "group_delay_ms",
            "impulse_response", "impulse_time_seconds",
        )
        for name in array_names:
            values = np.array(getattr(self, name), copy=True)
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        if self.phase_valid_mask is not None:
            raw_mask = np.asarray(self.phase_valid_mask)
            if raw_mask.dtype.kind != "b":
                raise TypeError("Sweep phase validity mask must be boolean.")
            mask = np.array(raw_mask, dtype=bool, copy=True)
            if mask.shape != self.frequencies_hz.shape:
                raise ValueError("Sweep phase validity mask must match the frequency axis.")
            mask.setflags(write=False)
            object.__setattr__(self, "phase_valid_mask", mask)
        if self.magnitude_valid_mask is not None:
            raw_magnitude_mask = np.asarray(self.magnitude_valid_mask)
            if raw_magnitude_mask.dtype.kind != "b":
                raise TypeError("Sweep magnitude validity mask must be boolean.")
            magnitude_mask = np.array(raw_magnitude_mask, dtype=bool, copy=True)
            if magnitude_mask.shape != self.frequencies_hz.shape:
                raise ValueError("Sweep magnitude validity mask must match the frequency axis.")
            magnitude_mask.setflags(write=False)
            object.__setattr__(self, "magnitude_valid_mask", magnitude_mask)
        group_delay_mask = derive_group_delay_valid_mask(
            self.frequencies_hz,
            self.group_delay_ms,
            phase_valid_mask=self.phase_valid_mask,
            candidate_mask=self.group_delay_valid_mask,
        )
        object.__setattr__(self, "group_delay_valid_mask", group_delay_mask)
        if self.calibration_source is not None and (
            not isinstance(self.calibration_source, str) or not self.calibration_source.strip()
        ):
            raise ValueError("Sweep calibration source must be a non-empty string when supplied.")
        if self.peak_arrival_delay_ms is not None:
            _finite_real(self.peak_arrival_delay_ms, "Задержка глобального пика импульсной характеристики")
        confidence = _finite_real(
            self.arrival_onset_confidence_db, "Достоверность определения прямого прихода"
        )
        if confidence < 0.0:
            raise ValueError("Достоверность определения прямого прихода не может быть отрицательной.")
        for name, value in (("timing_reference_id", self.timing_reference_id),
                            ("timing_session_id", self.timing_session_id)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string when supplied.")
        if (self.timing_reference_id is None) != (self.timing_session_id is None):
            raise ValueError("Timing reference and timing session IDs must be supplied together.")


def _as_mono_signal(values: np.ndarray, name: str, *, dtype: type = np.float64) -> np.ndarray:
    """Accept mono vectors (or N×1 captures), never flatten interleaved channels."""
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise TypeError(f"{name} должен содержать вещественные числовые отсчёты.")
    signal = np.asarray(raw, dtype=dtype)
    if signal.ndim == 2 and signal.shape[1] == 1:
        signal = signal[:, 0]
    if signal.ndim != 1:
        raise ValueError(f"{name} должен быть монофоническим одномерным сигналом.")
    return signal


def _validate_sample_rate(sample_rate: int) -> int:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
        raise TypeError("Частота дискретизации Sweep должна быть целым числом.")
    rate = int(sample_rate)
    if rate < 8000:
        raise ValueError("Частота дискретизации Sweep должна быть не ниже 8 кГц.")
    return rate


def _log_sweep(sample_rate: int, duration_seconds: float, f_start_hz: float,
               f_end_hz: float, level_dbfs: float) -> np.ndarray:
    rate = _validate_sample_rate(sample_rate)
    duration = _finite_real(duration_seconds, "Длительность Sweep")
    f0 = _finite_real(f_start_hz, "Начальная частота Sweep")
    f1 = _finite_real(f_end_hz, "Конечная частота Sweep")
    level = _finite_real(level_dbfs, "Уровень Sweep")
    if duration < 0.25 or duration > 30.0:
        raise ValueError("Длительность Sweep должна быть в диапазоне 0,25…30 секунд.")
    if not (0 < f0 < f1 < rate / 2.0):
        raise ValueError("Границы частот Sweep должны быть положительными и ниже Nyquist.")
    if not -40.0 <= level <= -1.0:
        raise ValueError("Пиковый уровень Sweep должен быть от −40 до −1 dBFS.")
    count = int(round(duration * rate))
    time_axis = np.arange(count, dtype=np.float64) / rate
    logarithm = np.log(f1 / f0)
    phase = (2.0 * np.pi * f0 * duration / logarithm) * (
        np.exp(time_axis * logarithm / duration) - 1.0
    )
    sweep = np.sin(phase)
    fade_count = max(1, min(int(rate * 0.025), count // 10))
    fade = np.ones(count, dtype=np.float64)
    ramp = np.sin(np.linspace(0.0, np.pi / 2.0, fade_count, endpoint=True)) ** 2
    fade[:fade_count] = ramp
    fade[-fade_count:] = ramp[::-1]
    sweep *= fade
    peak = float(np.max(np.abs(sweep)))
    sweep *= (10.0 ** (level / 20.0)) / max(peak, 1e-12)
    return sweep.astype(np.float32)


def _make_marker(sample_rate: int, duration_seconds: float,
                 f_start_hz: float, f_end_hz: float, level_dbfs: float) -> np.ndarray:
    rate = _validate_sample_rate(sample_rate)
    duration = _finite_real(duration_seconds, "Длительность временного маркера")
    f0 = _finite_real(f_start_hz, "Начальная частота маркера")
    f1 = _finite_real(f_end_hz, "Конечная частота маркера")
    level = _finite_real(level_dbfs, "Уровень маркера")
    if not 0.008 <= duration <= 0.2:
        raise ValueError("Длительность временного маркера должна быть 8…200 мс.")
    if not 0 < f0 < f1 < rate / 2.0:
        raise ValueError("Частоты временного маркера должны быть ниже Nyquist.")
    if not -40.0 <= level <= -1.0:
        raise ValueError("Уровень временного маркера должен быть от −40 до −1 dBFS.")
    count = int(round(duration * rate))
    time_axis = np.arange(count, dtype=np.float64) / rate
    logarithm = np.log(f1 / f0)
    phase = (2.0 * np.pi * f0 * duration / logarithm) * (
        np.exp(time_axis * logarithm / duration) - 1.0
    )
    marker = np.sin(phase)
    fade_count = max(1, min(int(rate * 0.003), count // 5))
    fade = np.ones(count, dtype=np.float64)
    ramp = np.sin(np.linspace(0.0, np.pi / 2.0, fade_count)) ** 2
    fade[:fade_count] = ramp
    fade[-fade_count:] = ramp[::-1]
    marker *= fade
    marker *= (10.0 ** (level / 20.0)) / max(float(np.max(np.abs(marker))), 1e-12)
    return marker.astype(np.float32)


def build_sweep_stimulus(
    sample_rate: int = 48000,
    *,
    sweep_duration_seconds: float = 5.0,
    start_frequency_hz: float = 20.0,
    end_frequency_hz: float = 20000.0,
    sweep_level_dbfs: float = -12.0,
    marker_duration_seconds: float = 0.025,
    marker_start_hz: float = 1500.0,
    marker_end_hz: float = 12000.0,
    marker_level_dbfs: float = -18.0,
    guard_seconds: float = 0.20,
    tail_seconds: float = 1.0,
    sweep_channel: int = 0,
) -> SweepStimulus:
    """Create stereo playback: reference markers on R and sweep on selected L/R."""
    rate = _validate_sample_rate(sample_rate)
    if isinstance(sweep_channel, bool) or not isinstance(sweep_channel, (int, np.integer)):
        raise TypeError("Канал Sweep должен быть целым индексом 0 или 1.")
    if sweep_channel not in (0, 1):
        raise ValueError("Канал Sweep должен быть 0 (L) или 1 (R).")
    guard = int(round(_finite_real(guard_seconds, "Guard") * rate))
    tail = int(round(_finite_real(tail_seconds, "Tail") * rate))
    if guard < int(0.02 * rate) or tail < int(0.1 * rate):
        raise ValueError("Guard должен быть ≥20 мс, хвост записи — ≥100 мс.")
    sweep = _log_sweep(
        rate, sweep_duration_seconds, start_frequency_hz, end_frequency_hz,
        sweep_level_dbfs
    )
    marker = _make_marker(
        rate, marker_duration_seconds, marker_start_hz, marker_end_hz,
        marker_level_dbfs
    )
    marker_start = guard
    sweep_start = marker_start + marker.size + guard
    marker_end = sweep_start + sweep.size + guard
    total = marker_end + marker.size + tail
    audio = np.zeros((total, 2), dtype=np.float32)
    audio[marker_start:marker_start + marker.size, 1] = marker
    audio[sweep_start:sweep_start + sweep.size, sweep_channel] += sweep
    audio[marker_end:marker_end + marker.size, 1] += marker

    # Exponential sweep inverse: time reversal with the inverse frequency weighting.
    reverse_time = np.arange(sweep.size, dtype=np.float64) / rate
    inverse = sweep[::-1].astype(np.float64) * np.exp(
        -reverse_time * np.log(float(end_frequency_hz) / float(start_frequency_hz))
        / float(sweep_duration_seconds)
    )
    convolution = fftconvolve(sweep.astype(np.float64), inverse, mode="full")
    # Normalize the inverse by the median magnitude of the sweep/inverse
    # convolution in its reliable central passband. Peak-normalizing the
    # impulse alone does not guarantee a unity transfer magnitude and caused
    # a measurable broadband gain error in end-to-end synthetic tests.
    fft_size = 1 << int(np.ceil(np.log2(convolution.size)))
    kernel_spectrum = np.abs(np.fft.rfft(convolution, n=fft_size))
    kernel_frequencies = np.fft.rfftfreq(fft_size, 1.0 / rate)
    sweep_ratio = float(end_frequency_hz) / float(start_frequency_hz)
    reference_low = max(100.0, float(start_frequency_hz) * sweep_ratio ** 0.25)
    reference_high = float(start_frequency_hz) * sweep_ratio ** 0.75
    reference_mask = (
        (kernel_frequencies >= reference_low)
        & (kernel_frequencies <= reference_high)
    )
    if not np.any(reference_mask):
        raise RuntimeError("Нет надёжной полосы для нормировки обратного фильтра Sweep.")
    reference_gain = float(np.median(kernel_spectrum[reference_mask]))
    if not np.isfinite(reference_gain) or reference_gain <= 1e-12:
        raise RuntimeError("Не удалось нормировать обратный фильтр Sweep.")
    inverse /= reference_gain
    return SweepStimulus(
        audio=audio,
        sweep=sweep,
        inverse_sweep=inverse.astype(np.float32),
        reference_marker=marker,
        sample_rate=rate,
        sweep_start_sample=sweep_start,
        marker_start_sample=marker_start,
        marker_end_sample=marker_end,
        sweep_channel=sweep_channel,
    )


def detect_timing_markers(
    recording: np.ndarray,
    marker: np.ndarray,
    expected_separation_samples: int,
    *,
    max_drift_ppm: float = 5000.0,
    first_search_samples: int | None = None,
    sample_rate: int = 48000,
    min_correlation: float = 0.2,
) -> TimingMarkers:
    """Detect pre/post acoustic markers with matched filtering and estimate clock drift."""
    signal = _as_mono_signal(recording, "Запись")
    reference = _as_mono_signal(marker, "Временной маркер")
    if isinstance(expected_separation_samples, bool) or not isinstance(expected_separation_samples, (int, np.integer)):
        raise TypeError("Расстояние между маркерами должно быть целым числом отсчётов.")
    expected = int(expected_separation_samples)
    sample_rate = _validate_sample_rate(sample_rate)
    if isinstance(max_drift_ppm, (bool, np.bool_)) or not isinstance(
        max_drift_ppm, (int, float, np.integer, np.floating)
    ):
        raise TypeError("Допустимый clock drift должен быть числовым значением.")
    if not math.isfinite(max_drift_ppm) or max_drift_ppm <= 0:
        raise ValueError("Допустимый clock drift должен быть положительным конечным числом.")
    if first_search_samples is not None and (
        isinstance(first_search_samples, bool)
        or not isinstance(first_search_samples, (int, np.integer))
    ):
        raise TypeError("Окно поиска должно быть целым числом отсчётов.")
    threshold = _finite_real(min_correlation, "Минимальная корреляция временного маркера")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Минимальная корреляция временного маркера должна быть в диапазоне 0..1.")
    if signal.size < reference.size * 2 or reference.size < 32:
        raise ValueError("Запись слишком короткая для обнаружения двух временных маркеров.")
    if expected <= reference.size:
        raise ValueError("Ожидаемое расстояние между маркерами некорректно.")
    if not np.all(np.isfinite(signal)) or not np.all(np.isfinite(reference)):
        raise ValueError("Запись или маркер содержит NaN/Inf.")
    centered_reference = reference - float(np.mean(reference))
    energy = float(np.dot(centered_reference, centered_reference))
    if energy <= 1e-12:
        raise ValueError("Опорный маркер не содержит измерительной энергии.")
    # Zero-mean normalized matched filtering: remove DC from both the marker
    # and each candidate window, then normalize by their local energies.
    # This makes the score invariant to recording gain and DC offset, and
    # prevents a louder unrelated transient winning on absolute amplitude.
    raw_correlation = np.abs(
        fftconvolve(signal, centered_reference[::-1], mode="valid")
    )
    cumulative_sum = np.concatenate((
        np.zeros(1, dtype=np.float64),
        np.cumsum(signal, dtype=np.float64),
    ))
    cumulative_energy = np.concatenate((
        np.zeros(1, dtype=np.float64),
        np.cumsum(np.square(signal, dtype=np.float64), dtype=np.float64),
    ))
    window_sum = cumulative_sum[reference.size:] - cumulative_sum[:-reference.size]
    window_energy = cumulative_energy[reference.size:] - cumulative_energy[:-reference.size]
    centered_window_energy = np.maximum(
        window_energy - np.square(window_sum) / reference.size, 0.0
    )
    denominator = np.sqrt(centered_window_energy * energy)
    correlation = np.divide(
        raw_correlation,
        denominator,
        out=np.zeros_like(raw_correlation),
        where=denominator > 1e-15,
    )
    # Round-off can put a normalized correlation a few ulps above unity.
    correlation = np.clip(correlation, 0.0, 1.0)
    first_limit = min(
        correlation.size,
        int(first_search_samples) if first_search_samples is not None
        else min(
            signal.size, int(1.0 * int(sample_rate)),
            max(1, expected // 2),
        ),
    )
    if first_limit < 1:
        raise ValueError("Не найдено окно поиска первого маркера.")
    first = int(np.argmax(correlation[:first_limit]))
    tolerance = max(
        int(reference.size),
        int(round(expected * float(max_drift_ppm) / 1_000_000.0)) + int(0.02 * int(sample_rate)),
    )
    second_center = first + expected
    second_low = max(first + reference.size, second_center - tolerance)
    second_high = min(correlation.size, second_center + tolerance + 1)
    if second_high <= second_low:
        raise ValueError("Второй временной маркер отсутствует в записи.")
    second = second_low + int(np.argmax(correlation[second_low:second_high]))
    first_score = float(correlation[first])
    second_score = float(correlation[second])
    if first_score < threshold or second_score < threshold:
        raise ValueError(
            "Недостаточная достоверность временных маркеров: "
            f"корреляция первого/второго = {first_score:.3f}/{second_score:.3f}, "
            f"требуется не менее {threshold:.3f}. Проверьте уровень, маршрутизацию "
            "и акустическую пригодность опорного канала."
        )
    observed = second - first
    drift = (observed / float(expected) - 1.0) * 1_000_000.0
    if abs(drift) > float(max_drift_ppm):
        raise ValueError(
            f"Clock drift {drift:+.0f} ppm превышает предел ±{max_drift_ppm:.0f} ppm."
        )
    return TimingMarkers(
        first_sample=first,
        second_sample=second,
        expected_separation_samples=expected,
        observed_separation_samples=observed,
        drift_ppm=float(drift),
        correlation_first=float(correlation[first]),
        correlation_second=float(correlation[second]),
    )


def correct_clock_drift(
    recording: np.ndarray, markers: TimingMarkers
) -> tuple[np.ndarray, float]:
    """Resample the recording to the output-clock timebase using both markers."""
    signal = _as_mono_signal(recording, "Запись", dtype=np.float32)
    if signal.size < 2:
        raise ValueError("Запись слишком короткая для коррекции clock drift.")
    if not np.all(np.isfinite(signal)):
        raise ValueError("Запись содержит NaN/Inf; коррекция clock drift невозможна.")
    if markers.expected_separation_samples <= 0 or markers.observed_separation_samples <= 0:
        raise ValueError("Расстояние между временными маркерами должно быть положительным.")
    if not math.isfinite(markers.drift_ppm):
        raise ValueError("Оценка clock drift должна быть конечной.")
    ratio = markers.expected_separation_samples / float(markers.observed_separation_samples)
    fraction = Fraction(ratio).limit_denominator(1_000_000)
    corrected = resample_poly(signal, fraction.numerator, fraction.denominator)
    return corrected.astype(np.float32, copy=False), float(markers.drift_ppm)


def deconvolve_sweep(
    recording: np.ndarray,
    sweep: np.ndarray,
    inverse_sweep: np.ndarray,
    sweep_start_sample: int,
    *,
    tail_samples: int | None = None,
) -> tuple[np.ndarray, float]:
    """Extract an impulse response and arrival delay from a recorded sweep."""
    signal = _as_mono_signal(recording, "Запись")
    excitation = _as_mono_signal(sweep, "Sweep")
    inverse = _as_mono_signal(inverse_sweep, "Обратный фильтр")
    if isinstance(sweep_start_sample, bool) or not isinstance(sweep_start_sample, (int, np.integer)):
        raise TypeError("Позиция Sweep должна быть целым числом отсчётов.")
    start = int(sweep_start_sample)
    if excitation.size < 128 or inverse.shape != excitation.shape:
        raise ValueError("Sweep и обратный фильтр имеют некорректную длину.")
    if start < 0 or start + excitation.size > signal.size:
        raise ValueError("Позиция Sweep выходит за границы записи.")
    if tail_samples is not None and (
        isinstance(tail_samples, bool) or not isinstance(tail_samples, (int, np.integer))
    ):
        raise TypeError("Длина хвоста должна быть целым числом отсчётов.")
    tail = int(tail_samples if tail_samples is not None else signal.size - start - excitation.size)
    if tail < 0:
        raise ValueError("Хвост записи не может быть отрицательным.")
    segment = signal[start:min(signal.size, start + excitation.size + tail)]
    convolution = fftconvolve(segment, inverse, mode="full")
    impulse_start = excitation.size - 1
    impulse = convolution[impulse_start:]
    if impulse.size < 32 or not np.all(np.isfinite(impulse)):
        raise ValueError("Не удалось извлечь корректную импульсную характеристику.")
    peak_magnitude = np.abs(impulse)
    peak_index = int(np.argmax(peak_magnitude))
    fractional_offset = 0.0
    if 0 < peak_index < peak_magnitude.size - 1:
        # Three-point parabolic interpolation in log magnitude estimates a
        # sub-sample peak location. This is materially finer than returning
        # an integer sample when converting acoustic arrival into DSP delay.
        tiny = np.finfo(np.float64).tiny
        left, center, right = np.log(
            np.maximum(peak_magnitude[peak_index - 1:peak_index + 2], tiny)
        )
        curvature = left - 2.0 * center + right
        if curvature < -1e-12:
            fractional_offset = float(
                np.clip(0.5 * (left - right) / curvature, -0.5, 0.5)
            )
    return impulse.astype(np.float32), float(peak_index + fractional_offset)


def _estimate_direct_arrival(
    impulse: np.ndarray,
    expected_arrival_samples: float,
    sample_rate: int,
    *,
    search_window_ms: float = 50.0,
) -> tuple[float, float, float]:
    """Estimate the first direct wave and its deconvolution threshold fraction.

    Search is centred on the known pre-roll position. The threshold is the
    greater of 1% of the local peak and an 8-MAD pre-arrival noise bound.
    A separate 6 dB confidence gate limits the weakest accepted direct wave
    to approximately 34 dB below the strongest event in a quiet recording.
    A short window after the first crossing estimates the first-wave peak,
    separately from any later, stronger reflection.

    """
    values = np.asarray(impulse, dtype=np.float64)
    rate = _validate_sample_rate(sample_rate)
    expected = _finite_real(expected_arrival_samples, "Ожидаемая позиция прямого прихода")
    window_ms = _finite_real(search_window_ms, "Окно поиска прямого прихода")
    if values.ndim != 1 or values.size < 32 or not np.all(np.isfinite(values)):
        raise ValueError("Импульсная характеристика должна быть конечным одномерным массивом.")
    if not 0.0 <= expected < values.size or not 1.0 <= window_ms <= 250.0:
        raise ValueError("Ожидаемая позиция или окно поиска прямого прихода вне допустимого диапазона.")
    radius = int(round(window_ms * rate / 1000.0))
    start = max(0, int(math.floor(expected)) - radius)
    end = min(values.size, int(math.ceil(expected)) + radius + 1)
    envelope = np.abs(values)
    local_peak = float(np.max(envelope[start:end]))
    if local_peak <= np.finfo(float).tiny:
        raise ValueError("В окне поиска не обнаружена энергия прямого акустического прихода.")
    noise_end = start
    noise_start = max(0, noise_end - int(round(0.020 * rate)))
    noise = envelope[noise_start:noise_end]
    if noise.size >= 16:
        noise_median = float(np.median(noise))
        noise_mad = float(np.median(np.abs(noise - noise_median))) * 1.4826
        noise_threshold = noise_median + 8.0 * noise_mad
    else:
        noise_threshold = 0.0
    # A later reflection may be much stronger than the direct wave. Keep the
    # relative floor low enough to detect a direct arrival about 34 dB below the
    # strongest event at the 6 dB confidence boundary; the robust pre-arrival
    # MAD bound remains the noise gate.
    threshold = max(local_peak * 0.01, noise_threshold, np.finfo(float).tiny)
    candidates = np.flatnonzero(envelope[start:end] >= threshold)
    if candidates.size == 0:
        raise ValueError("Не удалось определить начало прямого акустического прихода.")
    index = start + int(candidates[0])
    fractional = float(index)
    if index > 0:
        previous = float(envelope[index - 1])
        current = float(envelope[index])
        if current > previous:
            fractional = index - 1 + float(np.clip(
                (threshold - previous) / (current - previous), 0.0, 1.0
            ))
    direct_window_end = min(
        end, index + max(2, int(round(0.001 * rate)))
    )
    direct_peak = float(np.max(envelope[index:direct_window_end]))
    if direct_peak <= threshold:
        raise ValueError("Недостаточная энергия первого акустического прихода.")
    confidence_reference = max(noise_threshold, threshold, np.finfo(float).tiny)
    confidence_db = 20.0 * math.log10(direct_peak / confidence_reference)
    if confidence_db < 6.0:
        raise ValueError(
            f"Недостаточная достоверность прямого прихода: {confidence_db:.1f} dB "
            "над оценённым предшествующим шумом."
        )
    threshold_fraction = min(1.0, threshold / direct_peak)
    return fractional, max(0.0, confidence_db), threshold_fraction


def _deconvolution_onset_bias(
    sweep: np.ndarray,
    inverse_sweep: np.ndarray,
    sample_rate: int,
    threshold_fraction: float,
) -> float:
    """Calibrate the threshold crossing offset of the exact inverse-sweep kernel."""
    fraction = _finite_real(threshold_fraction, "Доля порога предзвонка")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("Доля порога предзвонка должна быть в диапазоне (0; 1].")
    kernel = fftconvolve(
        _as_mono_signal(sweep, "Sweep"),
        _as_mono_signal(inverse_sweep, "Обратный фильтр"),
        mode="full",
    )
    magnitude = np.abs(kernel)
    peak_index = int(np.argmax(magnitude))
    threshold = float(magnitude[peak_index]) * fraction
    search_start = max(
        0,
        peak_index - int(round(0.050 * _validate_sample_rate(sample_rate))),
    )
    crossings = np.flatnonzero(magnitude[search_start:peak_index + 1] >= threshold)
    if crossings.size == 0:
        raise ValueError("Не удалось откалибровать предзвонок обратного фильтра Sweep.")
    return float(search_start + int(crossings[0]) - peak_index)


def _impulse_response_gate(
    impulse: np.ndarray,
    arrival_samples: float,
    sample_rate: int,
    *,
    pre_ms: float = 5.0,
    post_ms: float = 500.0,
    fade_ms: float = 20.0,
) -> np.ndarray:
    """Apply an arrival-centred asymmetric gate without tapering the IR origin.

    The direct arrival is kept at unity. A short pre-arrival cosine ramp
    suppresses pre-ringing/noise; a longer post-arrival cosine ramp controls
    the reflection tail. This avoids applying a full-record Hann window whose
    coefficient can be near zero at an early direct arrival.
    """
    values = _as_mono_signal(impulse, "Импульсная характеристика")
    rate = _validate_sample_rate(sample_rate)
    arrival = _finite_real(arrival_samples, "Позиция прямого прихода")
    pre = _finite_real(pre_ms, "Предварительное окно")
    post = _finite_real(post_ms, "Окно после прямого прихода")
    fade = _finite_real(fade_ms, "Длительность плавного спада")
    if values.size < 32 or not np.all(np.isfinite(values)):
        raise ValueError("Импульсная характеристика должна содержать не менее 32 конечных отсчётов.")
    if not 0.0 <= arrival < values.size:
        raise ValueError("Позиция прямого прихода выходит за границы импульсной характеристики.")
    if pre < 0.0 or post <= 0.0 or fade <= 0.0 or fade > post:
        raise ValueError("Параметры окна должны удовлетворять: pre ≥ 0, post > 0, 0 < fade ≤ post.")

    arrival_index = int(round(arrival))
    start = max(0, int(math.floor(arrival - pre * rate / 1000.0)))
    end = min(values.size, int(math.ceil(arrival + post * rate / 1000.0)))
    if end - start < 4 or arrival_index >= end:
        raise ValueError("Недостаточная длина импульсной характеристики для заданного окна.")

    window = np.zeros(values.size, dtype=np.float64)
    if arrival_index > start:
        ramp = np.linspace(0.0, np.pi / 2.0, arrival_index - start, endpoint=True)
        window[start:arrival_index] = np.sin(ramp) ** 2
    window[arrival_index:end] = 1.0

    fade_count = min(max(2, int(round(fade * rate / 1000.0))), end - arrival_index)
    fade_start = end - fade_count
    fade_phase = np.linspace(0.0, np.pi, fade_count, endpoint=True)
    window[fade_start:end] *= 0.5 * (1.0 + np.cos(fade_phase))
    return window


def analyze_sweep_recording(
    recording: np.ndarray,
    stimulus: SweepStimulus,
    *,
    max_drift_ppm: float = 5000.0,
    min_marker_correlation: float = 0.2,
    timing_reference_id: str | None = None,
    timing_session_id: str | None = None,
    ir_gate_pre_ms: float = 5.0,
    ir_gate_post_ms: float = 500.0,
    ir_gate_fade_ms: float = 20.0,
    arrival_search_window_ms: float = 50.0,
) -> SweepAnalysis:
    """Correct clock drift, deconvolve the sweep, and return magnitude/phase/arrival."""
    if timing_reference_id is not None and (not isinstance(timing_reference_id, str) or not timing_reference_id.strip()):
        raise ValueError("ID временной опоры должен быть непустой строкой.")
    if timing_session_id is not None and (not isinstance(timing_session_id, str) or not timing_session_id.strip()):
        raise ValueError("ID сессии измерений должен быть непустой строкой.")
    if (timing_reference_id is None) != (timing_session_id is None):
        raise ValueError("ID временной опоры и сессии должны задаваться совместно.")
    signal = _as_mono_signal(recording, "Запись", dtype=np.float32)
    expected_delta = stimulus.marker_end_sample - stimulus.marker_start_sample
    markers = detect_timing_markers(
        signal, stimulus.reference_marker, expected_delta,
        max_drift_ppm=max_drift_ppm,
        first_search_samples=min(
            signal.size,
            stimulus.marker_start_sample + int(0.10 * stimulus.sample_rate),
        ),
        sample_rate=stimulus.sample_rate,
        min_correlation=min_marker_correlation,
    )
    corrected, drift = correct_clock_drift(signal, markers)
    # First marker is the acoustic time origin. Preserve its offset in the
    # corrected recording; the pre/post markers remove linear clock-rate error.
    corrected_first = int(round(
        markers.first_sample * markers.expected_separation_samples
        / float(markers.observed_separation_samples)
    ))
    # Start deconvolution 100 ms before the expected sweep arrival. This
    # preserves negative relative arrivals when the measured driver is closer
    # to the microphone than the right-CDT timing-reference speaker.
    guard_samples = (
        stimulus.sweep_start_sample
        - stimulus.marker_start_sample
        - stimulus.reference_marker.size
    )
    pre_roll_samples = min(
        int(round(0.100 * stimulus.sample_rate)),
        max(1, guard_samples // 2),
    )
    sweep_start = corrected_first + (
        stimulus.sweep_start_sample - stimulus.marker_start_sample
    ) - pre_roll_samples
    ir, peak_arrival_samples = deconvolve_sweep(
        corrected, stimulus.sweep, stimulus.inverse_sweep, sweep_start
    )
    arrival_threshold_samples, arrival_confidence_db, threshold_fraction = _estimate_direct_arrival(
        ir,
        pre_roll_samples,
        stimulus.sample_rate,
        search_window_ms=arrival_search_window_ms,
    )
    onset_bias_samples = _deconvolution_onset_bias(
        stimulus.sweep,
        stimulus.inverse_sweep,
        stimulus.sample_rate,
        threshold_fraction,
    )
    arrival_samples = arrival_threshold_samples - onset_bias_samples
    gate = _impulse_response_gate(
        ir,
        arrival_samples,
        stimulus.sample_rate,
        pre_ms=ir_gate_pre_ms,
        post_ms=ir_gate_post_ms,
        fade_ms=ir_gate_fade_ms,
    )
    fft_size = 1 << int(np.ceil(np.log2(max(4096, ir.size))))
    spectrum = np.fft.rfft(ir * gate, n=fft_size)
    frequencies = np.fft.rfftfreq(fft_size, 1.0 / stimulus.sample_rate)
    spectrum_magnitude = np.abs(spectrum)
    magnitude = 20.0 * np.log10(np.maximum(spectrum_magnitude, 1e-12))
    wrapped_phase = np.angle(spectrum)
    # Frequency-dependent noise floor estimated from the pre-arrival IR.
    noise_ir = np.asarray(ir, dtype=np.float64).copy()
    noise_end = max(0, int(math.floor(arrival_samples - 0.005 * stimulus.sample_rate)))
    noise_ir[noise_end:] = 0.0
    noise_spectrum = np.abs(np.fft.rfft(noise_ir, n=fft_size))
    response_noise_threshold = np.maximum(
        6.0 * noise_spectrum,
        float(np.max(spectrum_magnitude)) * 1e-6,
    )
    magnitude_valid_mask = spectrum_magnitude > response_noise_threshold
    phase_valid_mask = magnitude_valid_mask.copy()
    phase = unwrap_phase_valid_segments(wrapped_phase, phase_valid_mask)
    angular_frequency = 2.0 * np.pi * frequencies
    group_delay_ms = -1000.0 * np.gradient(phase, angular_frequency)
    times = (np.arange(ir.size, dtype=float) - pre_roll_samples) / stimulus.sample_rate
    arrival_ms = 1000.0 * (arrival_samples - pre_roll_samples) / stimulus.sample_rate
    return SweepAnalysis(
        frequencies_hz=frequencies,
        magnitude_db=magnitude,
        phase_rad=phase,
        group_delay_ms=group_delay_ms,
        impulse_response=ir,
        impulse_time_seconds=times,
        arrival_delay_ms=float(arrival_ms),
        clock_drift_ppm=float(drift),
        timing_markers=markers,
        timing_reference_id=timing_reference_id,
        timing_session_id=timing_session_id,
        arrival_onset_confidence_db=arrival_confidence_db,
        peak_arrival_delay_ms=(
            (peak_arrival_samples - pre_roll_samples)
            * 1000.0 / stimulus.sample_rate
        ),
        phase_valid_mask=phase_valid_mask,
        magnitude_valid_mask=magnitude_valid_mask,
    )


@dataclass(frozen=True)
class PhaseAlignment:
    phase_difference_deg: float
    delay_to_add_to_reference_ms: float
    residual_phase_deg: float


def phase_at_frequency(analysis: SweepAnalysis, frequency_hz: float) -> float:
    """Interpolate unwrapped phase linearly on the physical (Hz) frequency axis.

    Magnitude is commonly interpolated on a logarithmic frequency axis, but
    phase is a function of linear frequency: a pure time delay has
    phi(f) = -2*pi*f*t. Interpolating phase against log(f) biases delay and
    crossover phase estimates between measured FFT bins.
    """
    frequency = _finite_real(frequency_hz, "Частота анализа фазы")
    if frequency <= 0:
        raise ValueError("Частота для анализа фазы должна быть положительной.")
    f = np.asarray(analysis.frequencies_hz, dtype=float)
    phase = np.asarray(analysis.phase_rad, dtype=float)
    if f.ndim != 1 or phase.shape != f.shape:
        raise ValueError("Частотная ось и фаза должны иметь одинаковую одномерную форму.")
    if not np.all(np.isfinite(f)) or not np.all(np.isfinite(phase)):
        raise ValueError("Частотная ось или фаза содержат NaN/Inf.")
    if np.any(f < 0):
        raise ValueError("Частотная ось не может содержать отрицательные частоты.")
    valid = f > 0
    if np.count_nonzero(valid) < 2:
        raise ValueError("Недостаточно валидных точек для интерполяции фазы.")
    f, phase = f[valid], phase[valid]
    order = np.argsort(f)
    f, phase = f[order], phase[order]
    if np.any(np.diff(f) <= 0):
        raise ValueError("Частотная ось для интерполяции фазы содержит дубликаты.")
    if frequency < f[0] or frequency > f[-1]:
        raise ValueError(
            f"Частота {frequency:.1f} Hz находится вне измеренного диапазона "
            f"{f[0]:.1f}…{f[-1]:.1f} Hz."
        )
    upper = int(np.searchsorted(f, frequency, side="left"))
    upper = min(upper, f.size - 1)
    lower = max(0, upper - 1)
    if f[upper] == frequency:
        lower = upper
    if analysis.magnitude_valid_mask is not None:
        magnitude_mask = np.asarray(analysis.magnitude_valid_mask, dtype=bool)[valid][order]
        if not (magnitude_mask[lower] and magnitude_mask[upper]):
            raise ValueError(
                f"АЧХ на {frequency:.1f} Hz недостоверна: уровень сигнала "
                "ниже оценённого шумового порога."
            )
    if analysis.phase_valid_mask is not None:
        phase_mask = np.asarray(analysis.phase_valid_mask, dtype=bool)[valid][order]
        if not (phase_mask[lower] and phase_mask[upper]):
            raise ValueError(
                f"Фаза на {frequency:.1f} Hz недостоверна: уровень сигнала "
                "ниже оценённого шумового порога или находится в акустическом нуле."
            )
    return float(np.interp(frequency, f, phase))


def calculate_phase_alignment(
    reference_phase_rad: float,
    measured_phase_rad: float,
    frequency_hz: float,
    *,
    arrival_difference_ms: float = 0.0,
) -> PhaseAlignment:
    """Find a phase-cycle-consistent delay to add to the reference channel.

    Positive delay means delay the reference channel; negative delay means
    delay the measured channel by the absolute value. The arrival-time
    difference selects the physically nearest 2π phase-cycle solution.
    """
    reference = _finite_real(reference_phase_rad, "Опорная фаза")
    measured = _finite_real(measured_phase_rad, "Измеренная фаза")
    frequency = _finite_real(frequency_hz, "Частота сведения")
    arrival = _finite_real(arrival_difference_ms, "Разность времени прихода") / 1000.0
    if frequency <= 0:
        raise ValueError("Частота сведения должна быть положительной.")
    phase_delta = reference - measured
    base_delay = phase_delta / (2.0 * np.pi * frequency)
    cycle_period = 1.0 / frequency
    cycle = int(round((arrival - base_delay) / cycle_period))
    delay_seconds = base_delay + cycle * cycle_period
    corrected_reference_phase = reference - 2.0 * np.pi * frequency * delay_seconds
    residual = (corrected_reference_phase - measured + np.pi) % (2.0 * np.pi) - np.pi
    original = (measured - reference + np.pi) % (2.0 * np.pi) - np.pi
    return PhaseAlignment(
        phase_difference_deg=float(np.degrees(original)),
        delay_to_add_to_reference_ms=float(delay_seconds * 1000.0),
        residual_phase_deg=float(np.degrees(residual)),
    )


@dataclass(frozen=True)
class SweepSumResponse:
    frequencies_hz: np.ndarray
    magnitude_db: np.ndarray
    phase_rad: np.ndarray
    component_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("frequencies_hz", "magnitude_db", "phase_rad"):
            values = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if values.ndim != 1 or not np.all(np.isfinite(values)):
                raise ValueError(f"SweepSumResponse.{name} must be finite and one-dimensional.")
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        if not (
            self.frequencies_hz.shape == self.magnitude_db.shape == self.phase_rad.shape
        ):
            raise ValueError("Sweep sum frequency, magnitude and phase arrays must match.")


def coherent_sum_responses(
    analyses: dict[str, SweepAnalysis],
    *,
    gains_db: dict[str, float] | None = None,
    delays_ms: dict[str, float] | None = None,
    polarity_inverted: dict[str, bool] | None = None,
    phase_rotation_deg: dict[str, float] | None = None,
    frequency_min_hz: float = 20.0,
    frequency_max_hz: float = 20000.0,
    points: int = 2000,
) -> SweepSumResponse:
    """Coherently sum complex acoustic responses on their common measured band.

    Optional gain/delay/polarity values are additional adjustments applied to
    the measured responses; they are not inferred from normalized MMM data.
    No frequency extrapolation is performed.
    """
    if not isinstance(analyses, dict) or len(analyses) < 2:
        raise ValueError("Для когерентного суммирования нужны минимум два Sweep-измерения.")
    low = _finite_real(frequency_min_hz, "Нижняя частота суммирования")
    high = _finite_real(frequency_max_hz, "Верхняя частота суммирования")
    if not (0 < low < high):
        raise ValueError("Частотное окно суммирования некорректно.")
    if isinstance(points, bool) or not isinstance(points, int):
        raise TypeError("Количество точек сетки должно быть целым числом.")
    if not 128 <= points <= 20000:
        raise ValueError("Сетка суммирования должна содержать 128…20000 точек.")
    adjustment_maps = {
        "Gain": gains_db,
        "Delay": delays_ms,
        "Polarity": polarity_inverted,
        "Phase Rotation": phase_rotation_deg,
    }
    for label, mapping in adjustment_maps.items():
        if mapping is not None and not isinstance(mapping, dict):
            raise TypeError(f"{label}: настройки должны быть словарём по ID динамика.")
    cleaned = {}
    for component_id, analysis in analyses.items():
        if not isinstance(component_id, str) or not component_id.strip():
            raise ValueError("ID каждого Sweep-измерения должен быть непустой строкой.")
        raw_f, raw_m, raw_p = (np.asarray(analysis.frequencies_hz),
                               np.asarray(analysis.magnitude_db),
                               np.asarray(analysis.phase_rad))
        if any(array.dtype.kind not in "iuf" for array in (raw_f, raw_m, raw_p)):
            raise TypeError(f"Sweep для {component_id} должен содержать вещественные числовые массивы.")
        f, m, p = (np.asarray(array, dtype=float) for array in (raw_f, raw_m, raw_p))
        if f.ndim != 1 or m.shape != f.shape or p.shape != f.shape:
            raise ValueError(f"Частота, АЧХ и фаза Sweep для {component_id} должны иметь одинаковую 1D-форму.")
        if not (np.all(np.isfinite(f)) and np.all(np.isfinite(m)) and np.all(np.isfinite(p))):
            raise ValueError(f"Sweep для {component_id} содержит NaN/Inf.")
        if np.any(f < 0):
            raise ValueError(f"Sweep для {component_id} содержит отрицательные частоты.")
        valid = f > 0
        if np.count_nonzero(valid) < 2:
            raise ValueError(f"Недостаточно валидных данных Sweep для {component_id}.")
        order = np.argsort(f[valid])
        f, m, p = f[valid][order], m[valid][order], p[valid][order]
        if np.any(np.diff(f) <= 0):
            raise ValueError(f"Частотная ось Sweep для {component_id} содержит дубликаты.")
        magnitude_mask = analysis.magnitude_valid_mask
        if magnitude_mask is not None:
            magnitude_mask = np.asarray(magnitude_mask, dtype=bool)[valid][order]
        phase_mask = analysis.phase_valid_mask
        if phase_mask is not None:
            phase_mask = np.asarray(phase_mask, dtype=bool)[valid][order]
        cleaned[component_id] = (f, m, p, magnitude_mask, phase_mask)
    component_ids = set(cleaned)
    timing_identities = {
        (analysis.timing_reference_id, analysis.timing_session_id)
        for analysis in analyses.values()
    }
    if None in {identity[0] for identity in timing_identities} or None in {identity[1] for identity in timing_identities}:
        raise ValueError(
            "Когерентное суммирование запрещено: отсутствует ID общей временной опоры "
            "или сессии измерений. Повторите Sweep с заданной идентичностью опоры."
        )
    if len(timing_identities) != 1:
        raise ValueError(
            "Когерентное суммирование запрещено: измерения получены с разными "
            "временными опорами или в разных сессиях."
        )
    for label, mapping in adjustment_maps.items():
        if mapping is not None and not set(mapping).issubset(component_ids):
            raise ValueError(f"{label}: настройки содержат неизвестный ID динамика.")
    common_low = max(low, *(float(values[0][0]) for values in cleaned.values()))
    common_high = min(high, *(float(values[0][-1]) for values in cleaned.values()))
    if common_high <= common_low:
        raise ValueError("Sweep-измерения не имеют общего частотного диапазона.")
    grid = np.geomspace(common_low, common_high, points)
    total = np.zeros(grid.size, dtype=np.complex128)
    gains_db = gains_db or {}
    delays_ms = delays_ms or {}
    polarity_inverted = polarity_inverted or {}
    phase_rotation_deg = phase_rotation_deg or {}
    for component_id, (f, magnitude, phase, magnitude_mask, phase_mask) in cleaned.items():
        upper_indices = np.clip(np.searchsorted(f, grid, side="left"), 0, f.size - 1)
        lower_indices = np.clip(upper_indices - 1, 0, f.size - 1)
        exact_bins = f[upper_indices] == grid
        lower_indices[exact_bins] = upper_indices[exact_bins]
        if magnitude_mask is not None and not np.all(
            magnitude_mask[lower_indices] & magnitude_mask[upper_indices]
        ):
            raise ValueError(
                f"Когерентное суммирование запрещено: АЧХ Sweep для {component_id} "
                "недостоверна в части общего частотного диапазона."
            )
        if phase_mask is not None and not np.all(
            phase_mask[lower_indices] & phase_mask[upper_indices]
        ):
            raise ValueError(
                f"Когерентное суммирование запрещено: фаза Sweep для {component_id} "
                "недостоверна в части общего частотного диапазона."
            )
        mag = np.interp(np.log(grid), np.log(f), magnitude)
        # Phase must be interpolated against linear Hz, not log frequency:
        # this preserves the linear phase slope of a pure propagation delay.
        ph = np.interp(grid, f, phase)
        gain = _finite_real(gains_db.get(component_id, 0.0), f"{component_id}: Gain")
        delay = _finite_real(delays_ms.get(component_id, 0.0), f"{component_id}: Delay")
        rotation = _finite_real(phase_rotation_deg.get(component_id, 0.0), f"{component_id}: Phase Rotation")
        if not 0.0 <= rotation <= 360.0 or not np.isclose(rotation / 6.0, round(rotation / 6.0), rtol=0.0, atol=1e-8):
            raise ValueError(f"{component_id}: Phase Rotation должен быть 0…360° с шагом 6°.")
        inverted = polarity_inverted.get(component_id, False)
        if not isinstance(inverted, bool):
            raise TypeError(f"{component_id}: Polarity должна быть логическим значением.")
        polarity = -1.0 if inverted else 1.0
        transfer = (10.0 ** (mag / 20.0)) * np.exp(1j * ph)
        transfer *= 10.0 ** (gain / 20.0)
        transfer *= polarity * np.exp(-1j * 2.0 * np.pi * grid * delay / 1000.0)
        transfer *= np.exp(1j * np.deg2rad(rotation))
        total += transfer
    summed_magnitude = 20.0 * np.log10(np.maximum(np.abs(total), 1e-12))
    summed_phase = np.unwrap(np.angle(total))
    return SweepSumResponse(
        frequencies_hz=grid,
        magnitude_db=summed_magnitude,
        phase_rad=summed_phase,
        component_ids=tuple(cleaned.keys()),
    )


def coherent_sum_crossover_pair(
    analyses: dict[str, SweepAnalysis],
    first_id: str,
    second_id: str,
    crossover_hz: float,
    *,
    octave_width: float = 1.0,
    points: int = 512,
    gains_db: dict[str, float] | None = None,
    delays_ms: dict[str, float] | None = None,
    polarity_inverted: dict[str, bool] | None = None,
    phase_rotation_deg: dict[str, float] | None = None,
) -> SweepSumResponse:
    """Sum exactly two adjacent drivers in a local band around their crossover.

    octave_width is the total width in octaves (1.0 means Fc/√2…Fc·√2).
    A pair-only API makes it harder for callers to accidentally combine
    unrelated bands or left/right channels into one misleading full-range sum.
    """
    if first_id == second_id:
        raise ValueError("Для сведения нужны два разных динамика.")
    if first_id not in analyses or second_id not in analyses:
        raise ValueError("Нет Sweep-измерения одного из выбранных динамиков.")
    center = _finite_real(crossover_hz, "Частота раздела")
    width = _finite_real(octave_width, "Ширина окна")
    if center <= 0:
        raise ValueError("Частота раздела должна быть положительной.")
    if not 0 < width <= 4:
        raise ValueError("Ширина окна должна быть больше 0 и не более 4 октав.")
    ratio = 2.0 ** (width / 2.0)
    return coherent_sum_responses(
        {first_id: analyses[first_id], second_id: analyses[second_id]},
        frequency_min_hz=center / ratio,
        frequency_max_hz=center * ratio,
        points=points,
        gains_db=gains_db, delays_ms=delays_ms,
        polarity_inverted=polarity_inverted,
        phase_rotation_deg=phase_rotation_deg,
    )
