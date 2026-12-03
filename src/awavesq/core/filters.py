"""Stable RBJ biquad filter design and response evaluation.

Coefficients use the normalized a0=1 convention and the conventional
b0,b1,b2,a1,a2 ordering. This module has no DSP hardware or UI dependencies.
"""
from __future__ import annotations

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Biquad:
    b0: float
    b1: float
    b2: float
    a1: float
    a2: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in self.as_tuple()):
            raise ValueError("Biquad coefficients must be finite.")
        poles = np.roots((1.0, self.a1, self.a2))
        if np.any(np.abs(poles) >= 1.0):
            raise ValueError("Biquad denominator is not stable (pole outside unit circle).")

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return self.b0, self.b1, self.b2, self.a1, self.a2


def _validate_design(sample_rate_hz: float, frequency_hz: float, q: float) -> tuple[float, float, float]:
    sample_rate = float(sample_rate_hz)
    frequency = float(frequency_hz)
    quality = float(q)
    if not all(map(math.isfinite, (sample_rate, frequency, quality))):
        raise ValueError("Sample rate, frequency and Q must be finite.")
    if sample_rate < 8_000:
        raise ValueError("Sample rate must be at least 8000 Hz.")
    if not 0.0 < frequency < sample_rate / 2.0:
        raise ValueError("Filter frequency must be between 0 and Nyquist.")
    if not 0.05 <= quality <= 50.0:
        raise ValueError("Q must be in the supported range 0.05..50.")
    return sample_rate, frequency, quality


def peaking_eq(sample_rate_hz: float, frequency_hz: float, gain_db: float, q: float) -> Biquad:
    """Design a RBJ peaking EQ section using the standard Audio EQ Cookbook."""
    sample_rate, frequency, quality = _validate_design(sample_rate_hz, frequency_hz, q)
    gain = float(gain_db)
    if not math.isfinite(gain) or not -24.0 <= gain <= 24.0:
        raise ValueError("Peaking EQ gain must be in the range -24..24 dB.")
    amplitude = 10.0 ** (gain / 40.0)
    omega = 2.0 * math.pi * frequency / sample_rate
    cosine = math.cos(omega)
    alpha = math.sin(omega) / (2.0 * quality)
    a0 = 1.0 + alpha / amplitude
    return Biquad(
        b0=(1.0 + alpha * amplitude) / a0,
        b1=(-2.0 * cosine) / a0,
        b2=(1.0 - alpha * amplitude) / a0,
        a1=(-2.0 * cosine) / a0,
        a2=(1.0 - alpha / amplitude) / a0,
    )


def low_pass(sample_rate_hz: float, frequency_hz: float, q: float = 1.0 / math.sqrt(2.0)) -> Biquad:
    """Design a second-order low-pass biquad."""
    sample_rate, frequency, quality = _validate_design(sample_rate_hz, frequency_hz, q)
    omega = 2.0 * math.pi * frequency / sample_rate
    cosine = math.cos(omega)
    alpha = math.sin(omega) / (2.0 * quality)
    a0 = 1.0 + alpha
    return Biquad(
        b0=((1.0 - cosine) / 2.0) / a0,
        b1=(1.0 - cosine) / a0,
        b2=((1.0 - cosine) / 2.0) / a0,
        a1=(-2.0 * cosine) / a0,
        a2=(1.0 - alpha) / a0,
    )


def high_pass(sample_rate_hz: float, frequency_hz: float, q: float = 1.0 / math.sqrt(2.0)) -> Biquad:
    """Design a second-order high-pass biquad."""
    sample_rate, frequency, quality = _validate_design(sample_rate_hz, frequency_hz, q)
    omega = 2.0 * math.pi * frequency / sample_rate
    cosine = math.cos(omega)
    alpha = math.sin(omega) / (2.0 * quality)
    a0 = 1.0 + alpha
    return Biquad(
        b0=((1.0 + cosine) / 2.0) / a0,
        b1=(-(1.0 + cosine)) / a0,
        b2=((1.0 + cosine) / 2.0) / a0,
        a1=(-2.0 * cosine) / a0,
        a2=(1.0 - alpha) / a0,
    )


def frequency_response(
    sections: tuple[Biquad, ...] | list[Biquad],
    frequencies_hz: np.ndarray,
    sample_rate_hz: float,
) -> np.ndarray:
    """Return the complex cascade response without extrapolation or plotting."""
    sample_rate = float(sample_rate_hz)
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    if not math.isfinite(sample_rate) or sample_rate < 8_000:
        raise ValueError("Sample rate must be finite and at least 8000 Hz.")
    if frequencies.ndim != 1 or not np.all(np.isfinite(frequencies)):
        raise ValueError("Frequency axis must be a finite one-dimensional array.")
    if np.any(frequencies < 0) or np.any(frequencies > sample_rate / 2.0):
        raise ValueError("Frequency axis must remain within 0..Nyquist.")
    omega = 2.0 * np.pi * frequencies / sample_rate
    z1 = np.exp(-1j * omega)
    z2 = z1 * z1
    response = np.ones(frequencies.shape, dtype=np.complex128)
    for section in sections:
        numerator = section.b0 + section.b1 * z1 + section.b2 * z2
        denominator = 1.0 + section.a1 * z1 + section.a2 * z2
        if np.any(np.abs(denominator) < 1e-14):
            raise ValueError("Biquad response is singular on the requested frequency grid.")
        response *= numerator / denominator
    return response


def magnitude_db(response: np.ndarray, floor_db: float = -160.0) -> np.ndarray:
    """Convert complex transfer values to dB with an explicit numerical floor."""
    values = np.asarray(response, dtype=np.complex128)
    floor = float(floor_db)
    if not math.isfinite(floor) or floor >= 0:
        raise ValueError("Magnitude floor must be a finite negative dB value.")
    magnitude = np.abs(values)
    return 20.0 * np.log10(np.maximum(magnitude, 10.0 ** (floor / 20.0)))
