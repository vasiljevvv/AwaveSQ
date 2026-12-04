"""Complex response composition for a single DSP channel.

This module is vendor-neutral and contains no domain, UI, device or I/O dependencies.
"""
from __future__ import annotations

import math
from numbers import Real

import numpy as np

from awavesq.core.filters import Biquad


def _real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Real, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real numeric value.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def apply_channel_controls(
    response: np.ndarray,
    frequencies_hz: np.ndarray,
    *,
    sample_rate_hz: float,
    preamp_db: float = 0.0,
    delay_ms: float = 0.0,
    polarity_inverted: bool = False,
    phase_rotation_deg: float = 0.0,
) -> np.ndarray:
    """Apply channel-level gain, delay, polarity and constant phase rotation.

    Positive delay is a physical delay and therefore contributes
    exp(-j*2*pi*f*t). Phase rotation is a separate frequency-independent
    rotation, constrained to the A10D's stated 6-degree step grid.
    """
    raw_response = np.asarray(response)
    raw_frequencies = np.asarray(frequencies_hz)
    if raw_response.dtype.kind not in "iufc" or raw_frequencies.dtype.kind not in "iuf":
        raise TypeError("Response and frequency axis must be numeric.")
    transfer = np.asarray(raw_response, dtype=np.complex128)
    frequencies = np.asarray(raw_frequencies, dtype=np.float64)
    if transfer.ndim != 1 or frequencies.ndim != 1 or transfer.shape != frequencies.shape:
        raise ValueError("Response and frequency axis must be matching 1D arrays.")
    if not np.all(np.isfinite(transfer)) or not np.all(np.isfinite(frequencies)):
        raise ValueError("Response and frequency axis must contain only finite values.")
    sample_rate = _real(sample_rate_hz, "Sample rate")
    gain = _real(preamp_db, "Preamp")
    delay = _real(delay_ms, "Delay")
    rotation = _real(phase_rotation_deg, "Phase rotation")
    if sample_rate < 8_000:
        raise ValueError("Sample rate must be at least 8000 Hz.")
    if np.any(frequencies < 0.0) or np.any(frequencies > sample_rate / 2.0):
        raise ValueError("Frequency axis must remain within 0..Nyquist.")
    if not -60.0 <= gain <= 12.0:
        raise ValueError("Preamp must be in the range -60..12 dB.")
    if not 0.0 <= delay <= 15.0:
        raise ValueError("Awave A10D delay must be in the range 0..15 ms.")
    if not isinstance(polarity_inverted, bool):
        raise TypeError("Polarity inversion must be a boolean.")
    if not 0.0 <= rotation <= 360.0 or not math.isclose(
        rotation / 6.0, round(rotation / 6.0), rel_tol=0.0, abs_tol=1e-8
    ):
        raise ValueError("Phase rotation must be 0..360 degrees in 6-degree steps.")

    gain_linear = 10.0 ** (gain / 20.0)
    delay_phase = np.exp(-2j * np.pi * frequencies * delay / 1000.0)
    polarity = -1.0 if polarity_inverted else 1.0
    rotation_factor = np.exp(1j * np.deg2rad(rotation))
    return transfer * gain_linear * delay_phase * polarity * rotation_factor


def group_delay_ms(response: np.ndarray, frequencies_hz: np.ndarray) -> np.ndarray:
    """Estimate group delay from sampled phase on a strictly increasing Hz axis.

    Uses tau_g = -d(phi)/d(omega). The frequency grid must be dense enough that
    adjacent true phase changes are below pi; otherwise phase unwrapping is
    ambiguous. For known IIR sections, prefer cascade_group_delay_ms(), which
    evaluates the transfer derivative analytically and has no grid-unwrapping
    requirement.
    """
    raw_response = np.asarray(response)
    raw_frequencies = np.asarray(frequencies_hz)
    if raw_response.dtype.kind not in "iufc" or raw_frequencies.dtype.kind not in "iuf":
        raise TypeError("Response and frequency axis must be numeric.")
    transfer = np.asarray(raw_response, dtype=np.complex128)
    frequencies = np.asarray(raw_frequencies, dtype=np.float64)
    if transfer.ndim != 1 or frequencies.ndim != 1 or transfer.shape != frequencies.shape:
        raise ValueError("Response and frequency axis must be matching 1D arrays.")
    if frequencies.size < 3:
        raise ValueError("At least three frequency samples are required.")
    if not np.all(np.isfinite(transfer)) or not np.all(np.isfinite(frequencies)):
        raise ValueError("Response and frequency axis must contain only finite values.")
    if np.any(frequencies < 0.0) or np.any(np.diff(frequencies) <= 0.0):
        raise ValueError("Frequency axis must be non-negative and strictly increasing.")
    if np.any(np.abs(transfer) < 1e-14):
        raise ValueError("Group delay is undefined at response zeros.")
    phase = np.unwrap(np.angle(transfer))
    angular_frequency = 2.0 * np.pi * frequencies
    derivative = np.gradient(phase, angular_frequency, edge_order=2)
    return (-derivative * 1000.0).astype(np.float64)


def cascade_group_delay_ms(
    sections: tuple[Biquad, ...] | list[Biquad],
    frequencies_hz: np.ndarray,
    sample_rate_hz: float,
    *,
    delay_ms: float = 0.0,
) -> np.ndarray:
    """Calculate exact analytic group delay for a biquad cascade plus pure delay.

    The derivative of each biquad's complex transfer function is evaluated
    analytically with respect to normalized angular frequency. Section group
    delays add, and a physical channel delay contributes its exact constant
    value. This avoids finite-difference phase alias on logarithmic UI grids.
    """
    sample_rate = _real(sample_rate_hz, "Sample rate")
    delay = _real(delay_ms, "Delay")
    frequencies = np.asarray(frequencies_hz)
    if frequencies.dtype.kind not in "iuf":
        raise TypeError("Frequency axis must contain real numeric values.")
    frequencies = np.asarray(frequencies, dtype=np.float64)
    if sample_rate < 8_000:
        raise ValueError("Sample rate must be at least 8000 Hz.")
    if not 0.0 <= delay <= 15.0:
        raise ValueError("Awave A10D delay must be in the range 0..15 ms.")
    if frequencies.ndim != 1 or frequencies.size < 1:
        raise ValueError("Frequency axis must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(frequencies)) or np.any(frequencies < 0.0):
        raise ValueError("Frequency axis must contain finite non-negative values.")
    if np.any(frequencies > sample_rate / 2.0):
        raise ValueError("Frequency axis cannot exceed Nyquist.")

    if not isinstance(sections, (tuple, list)) or not all(
        isinstance(section, Biquad) for section in sections
    ):
        raise TypeError("sections must be a tuple or list of Biquad values.")
    omega = 2.0 * np.pi * frequencies / sample_rate
    z1 = np.exp(-1j * omega)
    z2 = z1 * z1
    total_samples = np.zeros(frequencies.shape, dtype=np.float64)
    for section in sections:
        numerator = section.b0 + section.b1 * z1 + section.b2 * z2
        denominator = 1.0 + section.a1 * z1 + section.a2 * z2
        if np.any(np.abs(numerator) < 1e-14):
            raise ValueError("Group delay is undefined at filter response zeros.")
        if np.any(np.abs(denominator) < 1e-14):
            raise ValueError("Filter response is singular on the requested frequency grid.")
        numerator_derivative = -1j * section.b1 * z1 - 2j * section.b2 * z2
        denominator_derivative = -1j * section.a1 * z1 - 2j * section.a2 * z2
        logarithmic_derivative = (
            numerator_derivative / numerator
            - denominator_derivative / denominator
        )
        total_samples -= np.imag(logarithmic_derivative)
    return total_samples * (1000.0 / sample_rate) + delay
