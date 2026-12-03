"""Magnitude-domain acoustic crossover targets and IIR synthesis.

The fitted sections are digital IIR biquads. The result is a magnitude fit only;
it does not claim phase alignment or acoustic summation of multiple drivers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import least_squares

from awavesq.core.filters import Biquad, frequency_response, high_pass, low_pass, magnitude_db


@dataclass(frozen=True, slots=True)
class CrossoverSolution:
    alignment: str
    family: str
    order: int
    frequency_hz: float
    filters: tuple[Biquad, ...]
    frequencies_hz: np.ndarray
    target_db: np.ndarray
    predicted_db: np.ndarray
    error_rms_db: float
    success: bool
    message: str


def _real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _axis(values: np.ndarray, *, minimum: int = 1) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise TypeError("Frequency axis must contain real numeric values.")
    result = np.asarray(raw, dtype=np.float64)
    if result.ndim != 1 or result.size < minimum or not np.all(np.isfinite(result)):
        raise ValueError(f"Frequency axis must be finite, one-dimensional and contain at least {minimum} points.")
    if np.any(result <= 0.0) or np.any(np.diff(result) <= 0.0):
        raise ValueError("Frequency axis must be positive and strictly increasing.")
    return result


def acoustic_crossover_target(
    frequencies_hz: np.ndarray,
    frequency_hz: float,
    order: int = 4,
    alignment: str = "lowpass",
    family: str = "Linkwitz-Riley",
) -> np.ndarray:
    """Return ideal LR or Butterworth acoustic magnitude (linear amplitude)."""
    frequencies = _axis(frequencies_hz)
    fc = _real(frequency_hz, "Crossover frequency")
    if fc <= 0.0:
        raise ValueError("Crossover frequency must be positive.")
    if alignment not in ("lowpass", "highpass"):
        raise ValueError("Alignment must be 'lowpass' or 'highpass'.")
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)):
        raise TypeError("Order must be an integer.")
    if int(order) not in (2, 4, 6, 8):
        raise ValueError("Supported acoustic orders are 2, 4, 6 and 8 (12–48 dB/oct).")
    if not isinstance(family, str):
        raise TypeError("Filter family must be a string.")
    key = family.strip().lower().replace("-", "").replace(" ", "")
    ratio = frequencies / fc
    if key in ("linkwitzriley", "lr"):
        denominator = (1.0 + ratio**4) ** (int(order) / 4.0)
    elif key == "butterworth":
        denominator = np.sqrt(1.0 + ratio ** (2 * int(order)))
    else:
        raise ValueError("Supported acoustic target families are Linkwitz-Riley and Butterworth.")
    if alignment == "lowpass":
        return 1.0 / denominator
    return ratio**int(order) / denominator


def synthesize_acoustic_crossover(
    frequencies_hz: np.ndarray,
    measured_response_db: np.ndarray,
    sample_rate_hz: float,
    acoustic_frequency_hz: float,
    acoustic_order: int = 4,
    alignment: str = "highpass",
    family: str = "Linkwitz-Riley",
    max_q: float = 15.0,
    fit_band_hz: tuple[float, float] | None = None,
    reference_band_hz: tuple[float, float] | None = None,
) -> CrossoverSolution:
    """Fit a cascade of IIR biquads to one measured acoustic crossover edge.

    Fitting is performed in dB over a local log-frequency window. LR uses
    repeated fixed-Q second-order Butterworth sections with a shared Fc;
    Butterworth permits independently fitted section Fc/Q values.
    """
    frequencies = _axis(frequencies_hz, minimum=32)
    measured_raw = np.asarray(measured_response_db)
    if measured_raw.dtype.kind not in "iuf":
        raise TypeError("Measured response must contain real numeric values.")
    measured = np.asarray(measured_raw, dtype=np.float64)
    if measured.ndim != 1 or measured.shape != frequencies.shape or not np.all(np.isfinite(measured)):
        raise ValueError("Measured response must be finite and match the frequency axis.")
    sample_rate = _real(sample_rate_hz, "Sample rate")
    fc = _real(acoustic_frequency_hz, "Acoustic crossover frequency")
    q_limit = _real(max_q, "Maximum Q")
    if sample_rate < 8_000.0 or not 0.0 < fc < sample_rate / 2.0:
        raise ValueError("Sample rate must be >=8000 Hz and crossover frequency below Nyquist.")
    if frequencies[-1] > sample_rate / 2.0:
        raise ValueError("Frequency axis cannot exceed Nyquist.")
    if alignment not in ("lowpass", "highpass"):
        raise ValueError("Alignment must be 'lowpass' or 'highpass'.")
    if isinstance(acoustic_order, (bool, np.bool_)) or acoustic_order not in (2, 4, 6, 8):
        raise ValueError("Acoustic order must be 2, 4, 6 or 8.")
    if not 0.30 < q_limit <= 15.0:
        raise ValueError("max_q must be greater than 0.30 and at most 15.")
    target_amp = acoustic_crossover_target(frequencies, fc, acoustic_order, alignment, family)
    target_db = 20.0 * np.log10(np.maximum(target_amp, 1e-9))

    if reference_band_hz is not None:
        if len(reference_band_hz) != 2:
            raise ValueError("Reference band must contain lower and upper frequencies.")
        ref_low, ref_high = (_real(v, "Reference-band edge") for v in reference_band_hz)
        if not 0.0 < ref_low < ref_high <= sample_rate / 2.0:
            raise ValueError("Reference band must be positive, ordered and below Nyquist.")
        reference = (frequencies >= ref_low) & (frequencies <= ref_high)
    elif alignment == "highpass":
        reference = (frequencies >= fc * 2.0) & (frequencies <= min(fc * 5.0, sample_rate * 0.45))
    else:
        reference = (frequencies >= max(frequencies[0], fc * 0.15)) & (frequencies <= fc * 0.45)
    if np.count_nonzero(reference) < 5:
        raise ValueError("At least five measured points are required in the normalization band.")
    target_db = target_db - float(np.median(target_db[reference]))
    normalized_measured = measured - float(np.median(measured[reference]))

    if fit_band_hz is None:
        fit_low, fit_high = float(frequencies[0]), float(frequencies[-1])
    else:
        if len(fit_band_hz) != 2:
            raise ValueError("Fit band must contain lower and upper frequencies.")
        fit_low, fit_high = (_real(v, "Fit-band edge") for v in fit_band_hz)
        if not 0.0 < fit_low < fit_high <= sample_rate / 2.0:
            raise ValueError("Fit band must be positive, ordered and below Nyquist.")
    local_low = max(10.0, fc / 2.0, fit_low)
    local_high = min(sample_rate * 0.45, fc * 2.0, fit_high)
    mask = (frequencies >= local_low) & (frequencies <= local_high)
    fit_f = frequencies[mask]
    if fit_f.size < 24:
        raise ValueError("At least 24 points are required around the crossover transition.")
    fit_measured, fit_target = normalized_measured[mask], target_db[mask]
    log_f = np.log(fit_f)
    spacing = np.gradient(log_f)
    weights = np.sqrt(spacing / np.mean(spacing))
    kind = high_pass if alignment == "highpass" else low_pass
    section_count = acoustic_order // 2
    key = family.strip().lower().replace("-", "").replace(" ", "")

    if key in ("linkwitzriley", "lr"):
        fixed_q = 1.0 / math.sqrt(2.0)

        def build(parameters: np.ndarray) -> tuple[Biquad, ...]:
            cutoff = float(np.exp(parameters[0]))
            return tuple(kind(sample_rate, cutoff, fixed_q) for _ in range(section_count))

        def residual(parameters: np.ndarray) -> np.ndarray:
            response = frequency_response(build(parameters), fit_f, sample_rate)
            return (fit_measured + magnitude_db(response) - fit_target) * weights

        result = least_squares(
            residual, np.asarray([math.log(fc)]),
            bounds=([math.log(max(10.0, fc / 4.0))],
                    [math.log(min(sample_rate * 0.45, fc * 4.0))]),
            method="trf", max_nfev=1200, ftol=1e-10, xtol=1e-10, gtol=1e-10,
        )
        filters = build(result.x)
        success, message = bool(result.success), str(result.message)
    elif key == "butterworth":
        candidates = []
        for count in range(section_count + 1):
            if count == 0:
                error = (fit_measured - fit_target) * weights
                candidates.append((float(np.sqrt(np.mean(error**2))), (), True, "No IIR sections required."))
                continue

            def build_general(parameters: np.ndarray) -> tuple[Biquad, ...]:
                return tuple(
                    kind(sample_rate, float(np.exp(parameters[2*i])), float(np.exp(parameters[2*i+1])))
                    for i in range(count)
                )

            initial = np.tile([math.log(fc), math.log(1.0 / math.sqrt(2.0))], count)
            lower = np.tile([math.log(max(10.0, fc / 4.0)), math.log(0.30)], count)
            upper = np.tile([math.log(min(sample_rate * 0.45, fc * 4.0)), math.log(q_limit)], count)

            def residual_general(parameters: np.ndarray) -> np.ndarray:
                response = frequency_response(build_general(parameters), fit_f, sample_rate)
                return (fit_measured + magnitude_db(response) - fit_target) * weights

            result = least_squares(
                residual_general, initial, bounds=(lower, upper), method="trf",
                max_nfev=1600, ftol=1e-10, xtol=1e-10, gtol=1e-10,
            )
            filters_candidate = build_general(result.x)
            score = float(np.sqrt(np.mean(residual_general(result.x)**2))) + 0.03 * count
            candidates.append((score, filters_candidate, bool(result.success), str(result.message)))
        _, filters, success, message = min(candidates, key=lambda item: item[0])
    else:
        raise ValueError("Supported acoustic target families are Linkwitz-Riley and Butterworth.")

    response = frequency_response(filters, frequencies, sample_rate)
    predicted = measured + magnitude_db(response)
    fit_error = normalized_measured[mask] + magnitude_db(frequency_response(filters, fit_f, sample_rate)) - target_db[mask]
    rms = float(np.sqrt(np.mean(fit_error**2)))
    return CrossoverSolution(
        alignment=alignment, family=family, order=int(acoustic_order), frequency_hz=fc,
        filters=tuple(filters), frequencies_hz=frequencies.copy(), target_db=target_db,
        predicted_db=predicted, error_rms_db=rms, success=success, message=message,
    )
