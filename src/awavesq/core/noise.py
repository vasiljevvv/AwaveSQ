"""Band-wise ambient-noise preflight for USB microphone recordings."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np


@dataclass(frozen=True, slots=True)
class NoiseMarginResult:
    center_frequencies_hz: np.ndarray
    background_power: np.ndarray
    active_power: np.ndarray
    estimated_signal_power: np.ndarray
    margin_db: np.ndarray
    valid_mask: np.ndarray
    passed_mask: np.ndarray
    recommended_margin_db: float

    def __post_init__(self) -> None:
        names = ("center_frequencies_hz", "background_power", "active_power", "estimated_signal_power", "margin_db")
        size = None
        for name in names:
            values = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if values.ndim != 1 or (size is not None and values.size != size):
                raise ValueError("Noise margin arrays must be one-dimensional and have equal lengths.")
            size = values.size
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        for name in ("valid_mask", "passed_mask"):
            values = np.array(getattr(self, name), dtype=bool, copy=True)
            if values.shape != (size,):
                raise ValueError("Noise margin masks must match the frequency axis.")
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        if np.any(self.passed_mask & ~self.valid_mask):
            raise ValueError("An invalid frequency band cannot pass the noise preflight.")


def _average_band_power(signal: np.ndarray, sample_rate_hz: int, segment_length: int, hop_length: int, bands: np.ndarray) -> np.ndarray:
    window = np.hanning(segment_length)
    scale = float(np.sum(window ** 2))
    accumulated = np.zeros(bands.shape[0], dtype=np.float64)
    counts = np.zeros(bands.shape[0], dtype=np.int64)
    frequencies = np.fft.rfftfreq(segment_length, 1.0 / sample_rate_hz)
    for start in range(0, signal.size - segment_length + 1, hop_length):
        frame = signal[start:start + segment_length]
        power = np.abs(np.fft.rfft(frame * window)) ** 2 / scale
        for index, (low, high) in enumerate(bands):
            selected = (frequencies >= low) & (frequencies < high)
            if np.count_nonzero(selected) >= 2:
                accumulated[index] += float(np.sum(power[selected]))
                counts[index] += 1
    result = np.full(bands.shape[0], np.nan, dtype=np.float64)
    valid = counts > 0
    result[valid] = accumulated[valid] / counts[valid]
    return result


def analyze_ambient_noise_margin(
    background_recording: np.ndarray, active_recording: np.ndarray, sample_rate_hz: int,
    *, segment_length_samples: int = 65_536, hop_length_samples: int = 32_768,
    recommended_margin_db: float = 30.0,
) -> NoiseMarginResult:
    """Estimate per-band test-signal margin above ambient noise.

    The active recording must contain the test signal plus ambient noise. The
    two recordings must use the same USB mic, channel, gain and sample rate.
    Estimated signal power is active minus background power; no SPL is inferred.
    """
    arrays = []
    for name, value in (("background_recording", background_recording), ("active_recording", active_recording)):
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf":
            raise TypeError(f"{name} must contain real numeric samples.")
        signal = np.asarray(raw, dtype=np.float64)
        if signal.ndim == 2 and signal.shape[1] == 1:
            signal = signal[:, 0]
        if signal.ndim != 1 or not np.isfinite(signal).all():
            raise ValueError(f"{name} must be a finite mono recording.")
        if signal.size < segment_length_samples:
            raise ValueError(f"{name} is too short for the selected FFT window.")
        arrays.append(signal)
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int) or sample_rate_hz < 8_000:
        raise ValueError("sample_rate_hz must be an integer of at least 8000 Hz.")
    if isinstance(segment_length_samples, bool) or not isinstance(segment_length_samples, int) or segment_length_samples < 1024:
        raise ValueError("segment_length_samples must be an integer of at least 1024.")
    if isinstance(hop_length_samples, bool) or not isinstance(hop_length_samples, int) or not 1 <= hop_length_samples <= segment_length_samples:
        raise ValueError("hop_length_samples must be in 1..segment_length_samples.")
    if isinstance(recommended_margin_db, (bool, np.bool_)) or not isinstance(
        recommended_margin_db, (Real, np.integer, np.floating)
    ):
        raise TypeError("recommended_margin_db must be a real numeric value.")
    if not np.isfinite(recommended_margin_db) or recommended_margin_db <= 0:
        raise ValueError("recommended_margin_db must be positive and finite.")
    centers = 1000.0 * (2.0 ** (np.arange(-17, 14, dtype=np.float64) / 3.0))
    centers = centers[(centers >= 20.0) & (centers <= min(20_000.0, sample_rate_hz / 2.0))]
    ratio = 2.0 ** (1.0 / 6.0)
    bands = np.column_stack((centers / ratio, centers * ratio))
    background = _average_band_power(arrays[0], sample_rate_hz, segment_length_samples, hop_length_samples, bands)
    active = _average_band_power(arrays[1], sample_rate_hz, segment_length_samples, hop_length_samples, bands)
    estimated_signal = active - background
    valid = np.isfinite(background) & np.isfinite(active) & (background > np.finfo(float).tiny) & (estimated_signal > 0.0)
    margin = np.full(centers.shape, np.nan, dtype=np.float64)
    margin[valid] = 10.0 * np.log10(estimated_signal[valid] / background[valid])
    passed = valid & (margin >= recommended_margin_db)
    return NoiseMarginResult(centers, background, active, estimated_signal, margin, valid, passed, float(recommended_margin_db))
