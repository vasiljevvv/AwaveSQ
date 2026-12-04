"""Magnitude-domain acoustic crossover targets and IIR synthesis.

The fitted sections are digital IIR biquads. The result is a magnitude fit only;
it does not claim phase alignment or acoustic summation of multiple drivers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import bessel, butter

from awavesq.core.filters import Biquad, frequency_response, high_pass, low_pass, magnitude_db


def _immutable_solution_arrays(
    frequencies_hz: np.ndarray,
    target_db: np.ndarray,
    predicted_db: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frequencies = np.array(frequencies_hz, dtype=np.float64, copy=True)
    target = np.array(target_db, dtype=np.float64, copy=True)
    predicted = np.array(predicted_db, dtype=np.float64, copy=True)
    if (
        frequencies.ndim != 1
        or frequencies.size < 1
        or not np.all(np.isfinite(frequencies))
        or np.any(frequencies <= 0.0)
        or np.any(np.diff(frequencies) <= 0.0)
    ):
        raise ValueError("Crossover solution frequencies must be positive and strictly increasing.")
    if (
        target.shape != frequencies.shape
        or predicted.shape != frequencies.shape
        or not np.all(np.isfinite(target))
        or not np.all(np.isfinite(predicted))
    ):
        raise ValueError("Crossover solution traces must be finite and match the frequency axis.")
    for values in (frequencies, target, predicted):
        values.setflags(write=False)
    return frequencies, target, predicted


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

    def __post_init__(self) -> None:
        frequencies, target, predicted = _immutable_solution_arrays(
            self.frequencies_hz, self.target_db, self.predicted_db
        )
        object.__setattr__(self, "frequencies_hz", frequencies)
        object.__setattr__(self, "target_db", target)
        object.__setattr__(self, "predicted_db", predicted)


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
    sample_rate_hz: float | None = None,
) -> np.ndarray:
    """Return ideal LR or Butterworth acoustic magnitude (linear amplitude).

    When a sample rate is supplied, use the bilinear-transform prewarped
    frequency ratio so the target matches the digital IIR realization.
    Without it, return the analog-prototype target.
    """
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
    if sample_rate_hz is None:
        log_ratio = np.log(frequencies) - math.log(fc)
    else:
        sample_rate = _real(sample_rate_hz, "Sample rate")
        if sample_rate < 8_000.0 or fc >= sample_rate / 2.0:
            raise ValueError("Sample rate must be >=8000 Hz and Fc below Nyquist.")
        if frequencies[-1] > sample_rate / 2.0:
            raise ValueError("Frequency axis cannot exceed Nyquist.")
        warped = np.tan(np.pi * frequencies / sample_rate)
        warped_cutoff = math.tan(math.pi * fc / sample_rate)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio = np.log(warped) - math.log(warped_cutoff)
        log_ratio = np.where(frequencies >= sample_rate / 2.0, np.inf, log_ratio)
    if key in ("linkwitzriley", "lr"):
        # A true LR-N target is the squared magnitude of a Butterworth N/2
        # prototype. Both branches are therefore -6.0206 dB at Fc.
        exponent = int(order) * log_ratio
        if alignment == "lowpass":
            return np.exp(-np.logaddexp(0.0, exponent))
        return np.exp(-np.logaddexp(0.0, -exponent))
    if key == "butterworth":
        exponent = 2 * int(order) * log_ratio
        if alignment == "lowpass":
            return np.exp(-0.5 * np.logaddexp(0.0, exponent))
        return np.exp(-0.5 * np.logaddexp(0.0, -exponent))
    raise ValueError("Supported acoustic target families are Linkwitz-Riley and Butterworth.")


def design_electrical_crossover(
    sample_rate_hz: int,
    frequency_hz: float,
    *,
    filter_type: str,
    alignment: str,
    slope_db_oct: int,
) -> tuple[Biquad, ...]:
    """Design a digital IIR HPF/LPF stage for a generic DSP response model."""
    sample_rate = _real(sample_rate_hz, "Sample rate")
    cutoff = _real(frequency_hz, "Crossover frequency")
    if sample_rate < 8_000 or not 0.0 < cutoff < sample_rate / 2.0:
        raise ValueError("Crossover frequency must be positive and below Nyquist.")
    if filter_type not in ("high_pass", "low_pass"):
        raise ValueError("filter_type must be high_pass or low_pass.")
    if alignment not in ("butterworth", "bessel", "linkwitz_riley"):
        raise ValueError("Unsupported electrical crossover alignment.")
    if isinstance(slope_db_oct, (bool, np.bool_)) or not isinstance(
        slope_db_oct, (int, np.integer)
    ):
        raise TypeError("Electrical crossover slope must be an integer.")
    if int(slope_db_oct) not in (6, 12, 18, 24, 30, 36, 42, 48):
        raise ValueError("Unsupported electrical crossover slope.")
    order = int(slope_db_oct) // 6
    if alignment == "linkwitz_riley":
        if slope_db_oct not in (12, 24, 36, 48):
            raise ValueError("Linkwitz-Riley requires 12, 24, 36 or 48 dB/oct.")
        prototype_order = order // 2
        sos = butter(
            prototype_order, cutoff,
            btype="highpass" if filter_type == "high_pass" else "lowpass",
            fs=sample_rate, output="sos",
        )
        sos = np.concatenate((sos, sos), axis=0)
    elif alignment == "butterworth":
        sos = butter(
            order, cutoff,
            btype="highpass" if filter_type == "high_pass" else "lowpass",
            fs=sample_rate, output="sos",
        )
    else:
        sos = bessel(
            order, cutoff,
            btype="highpass" if filter_type == "high_pass" else "lowpass",
            fs=sample_rate, output="sos", norm="mag",
        )
    sections = []
    for row in sos:
        b0, b1, b2, a0, a1, a2 = (float(value) for value in row)
        sections.append(Biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0))
    return tuple(sections)


def _log_frequency_weights(frequencies_hz: np.ndarray) -> np.ndarray:
    """Equalize local log-frequency density without weighting gaps between windows."""
    log_f = np.log(frequencies_hz)
    if log_f.size < 2:
        return np.ones(log_f.size, dtype=np.float64)
    differences = np.diff(log_f)
    typical_spacing = float(np.median(differences))
    boundaries = np.flatnonzero(differences > 3.0 * typical_spacing) + 1
    weights = np.empty(log_f.size, dtype=np.float64)
    for indices in np.split(np.arange(log_f.size), boundaries):
        if indices.size == 1:
            weights[indices] = 1.0
            continue
        local_spacing = np.gradient(log_f[indices])
        weights[indices] = np.sqrt(local_spacing / np.mean(local_spacing))
    return weights


def _design_lr_sections(
    sample_rate_hz: float, cutoff_hz: float, order: int, alignment: str
) -> tuple[Biquad, ...]:
    """Build the exact LR-N transfer as two cascaded Butterworth N/2 filters."""
    kind = "lowpass" if alignment == "lowpass" else "highpass"
    sos = butter(order // 2, cutoff_hz, btype=kind, fs=sample_rate_hz, output="sos")
    sections: list[Biquad] = []
    for row in sos:
        b0, b1, b2, a0, a1, a2 = (float(value) for value in row)
        sections.append(Biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0))
    return tuple(sections + sections)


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

    Fitting is performed in dB over a local log-frequency window. LR-N is
    constructed as two cascaded Butterworth N/2 prototypes, preserving the
    textbook -6 dB acoustic magnitude at Fc. Butterworth permits independently
    fitted section Fc/Q values.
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
    if isinstance(acoustic_order, (bool, np.bool_)) or not isinstance(
        acoustic_order, (int, np.integer)
    ):
        raise TypeError("Acoustic order must be an integer.")
    if int(acoustic_order) not in (2, 4, 6, 8):
        raise ValueError("Acoustic order must be 2, 4, 6 or 8.")
    if not 0.30 < q_limit <= 15.0:
        raise ValueError("max_q must be greater than 0.30 and at most 15.")
    target_amp = acoustic_crossover_target(
        frequencies, fc, acoustic_order, alignment, family, sample_rate
    )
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
    weights = _log_frequency_weights(fit_f)
    kind = high_pass if alignment == "highpass" else low_pass
    section_count = acoustic_order // 2
    key = family.strip().lower().replace("-", "").replace(" ", "")

    if key in ("linkwitzriley", "lr"):
        def build(parameters: np.ndarray) -> tuple[Biquad, ...]:
            cutoff = float(np.exp(parameters[0]))
            return _design_lr_sections(sample_rate, cutoff, acoustic_order, alignment)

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

            def build_general(
                parameters: np.ndarray, section_count: int = count
            ) -> tuple[Biquad, ...]:
                return tuple(
                    kind(
                        sample_rate,
                        float(np.exp(parameters[2 * index])),
                        float(np.exp(parameters[2 * index + 1])),
                    )
                    for index in range(section_count)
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


@dataclass(frozen=True, slots=True)
class BandpassCrossoverSolution:
    """Joint magnitude-domain HPF+LPF IIR fit for one measured driver."""
    highpass_frequency_hz: float
    lowpass_frequency_hz: float
    highpass_order: int
    lowpass_order: int
    family: str
    filters: tuple[Biquad, ...]
    frequencies_hz: np.ndarray
    target_db: np.ndarray
    predicted_db: np.ndarray
    error_rms_db: float
    success: bool
    message: str

    def __post_init__(self) -> None:
        frequencies, target, predicted = _immutable_solution_arrays(
            self.frequencies_hz, self.target_db, self.predicted_db
        )
        object.__setattr__(self, "frequencies_hz", frequencies)
        object.__setattr__(self, "target_db", target)
        object.__setattr__(self, "predicted_db", predicted)


def acoustic_bandpass_target(
    frequencies_hz: np.ndarray,
    highpass_frequency_hz: float,
    highpass_order: int,
    lowpass_frequency_hz: float,
    lowpass_order: int,
    family: str = "Linkwitz-Riley",
    sample_rate_hz: float | None = None,
) -> np.ndarray:
    """Return the product of ideal acoustic HPF and LPF magnitude targets."""
    high = acoustic_crossover_target(
        frequencies_hz, highpass_frequency_hz, highpass_order, "highpass", family,
        sample_rate_hz,
    )
    low = acoustic_crossover_target(
        frequencies_hz, lowpass_frequency_hz, lowpass_order, "lowpass", family,
        sample_rate_hz,
    )
    return high * low


def synthesize_acoustic_bandpass(
    frequencies_hz: np.ndarray,
    measured_response_db: np.ndarray,
    sample_rate_hz: float,
    highpass_frequency_hz: float,
    highpass_order: int,
    lowpass_frequency_hz: float,
    lowpass_order: int,
    family: str = "Linkwitz-Riley",
    max_q: float = 15.0,
    fit_band_hz: tuple[float, float] | None = None,
    reference_band_hz: tuple[float, float] | None = None,
) -> BandpassCrossoverSolution:
    """Jointly fit both transition edges with a cascade of IIR biquads.

    The optimizer evaluates the complete HPF+LPF cascade in one objective.
    This avoids the edge-to-edge compensation error of sequential fitting.
    The returned result is magnitude-only; phase summation is a separate task.
    """
    frequencies = _axis(frequencies_hz, minimum=48)
    measured_raw = np.asarray(measured_response_db)
    if measured_raw.dtype.kind not in "iuf":
        raise TypeError("Measured response must contain real numeric values.")
    measured = np.asarray(measured_raw, dtype=np.float64)
    if measured.ndim != 1 or measured.shape != frequencies.shape or not np.all(np.isfinite(measured)):
        raise ValueError("Measured response must be finite and match the frequency axis.")
    sample_rate = _real(sample_rate_hz, "Sample rate")
    hp_fc = _real(highpass_frequency_hz, "HPF frequency")
    lp_fc = _real(lowpass_frequency_hz, "LPF frequency")
    q_limit = _real(max_q, "Maximum Q")
    if sample_rate < 8_000.0 or not 0.0 < hp_fc < lp_fc < sample_rate / 2.0:
        raise ValueError("Require sample rate >=8000 Hz and 0 < HPF < LPF < Nyquist.")
    if frequencies[-1] > sample_rate / 2.0:
        raise ValueError("Frequency axis cannot exceed Nyquist.")
    for value, name in ((highpass_order, "HPF"), (lowpass_order, "LPF")):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} order must be an integer.")
        if int(value) not in (2, 4, 6, 8):
            raise ValueError(f"{name} order must be 2, 4, 6 or 8.")
    if not 0.30 < q_limit <= 15.0:
        raise ValueError("max_q must be greater than 0.30 and at most 15.")
    if not isinstance(family, str):
        raise TypeError("Filter family must be a string.")
    family_key = family.strip().lower().replace("-", "").replace(" ", "")
    if family_key not in ("linkwitzriley", "lr", "butterworth"):
        raise ValueError("Supported families are Linkwitz-Riley and Butterworth.")

    target_amp = acoustic_bandpass_target(
        frequencies, hp_fc, int(highpass_order), lp_fc, int(lowpass_order), family,
        sample_rate,
    )
    target_db = 20.0 * np.log10(np.maximum(target_amp, 1e-9))
    if reference_band_hz is None:
        reference = (
            (frequencies >= hp_fc * 1.5)
            & (frequencies <= lp_fc * 0.70)
        )
    else:
        if len(reference_band_hz) != 2:
            raise ValueError("Reference band must contain lower and upper frequencies.")
        ref_low, ref_high = (_real(v, "Reference-band edge") for v in reference_band_hz)
        if not 0.0 < ref_low < ref_high <= sample_rate / 2.0:
            raise ValueError("Reference band must be positive, ordered and below Nyquist.")
        reference = (frequencies >= ref_low) & (frequencies <= ref_high)
    if np.count_nonzero(reference) < 5:
        raise ValueError("At least five points are required in the common passband for normalization.")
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
    hp_low, hp_high = max(10.0, hp_fc / 2.0, fit_low), min(sample_rate * 0.45, hp_fc * 2.0, fit_high)
    lp_low, lp_high = max(10.0, lp_fc / 2.0, fit_low), min(sample_rate * 0.45, lp_fc * 2.0, fit_high)
    fit_mask = (
        ((frequencies >= hp_low) & (frequencies <= hp_high))
        | ((frequencies >= lp_low) & (frequencies <= lp_high))
    )
    fit_f = frequencies[fit_mask]
    if fit_f.size < 32:
        raise ValueError("At least 32 points are required across the two transition regions.")
    fit_measured, fit_target = normalized_measured[fit_mask], target_db[fit_mask]
    weights = _log_frequency_weights(fit_f)
    hp_sections, lp_sections = int(highpass_order) // 2, int(lowpass_order) // 2

    def build_lr(parameters: np.ndarray) -> tuple[Biquad, ...]:
        hp_cutoff, lp_cutoff = np.exp(parameters)
        return (
            _design_lr_sections(sample_rate, float(hp_cutoff), int(highpass_order), "highpass")
            + _design_lr_sections(sample_rate, float(lp_cutoff), int(lowpass_order), "lowpass")
        )

    def residual_lr(parameters: np.ndarray) -> np.ndarray:
        response = frequency_response(build_lr(parameters), fit_f, sample_rate)
        return (fit_measured + magnitude_db(response) - fit_target) * weights

    if family_key in ("linkwitzriley", "lr"):
        result = least_squares(
            residual_lr, np.log([hp_fc, lp_fc]),
            bounds=(
                np.log([max(10.0, hp_fc / 4.0), max(10.0, lp_fc / 4.0)]),
                np.log([min(sample_rate * 0.45, hp_fc * 4.0), min(sample_rate * 0.45, lp_fc * 4.0)]),
            ),
            method="trf", max_nfev=1800, ftol=1e-10, xtol=1e-10, gtol=1e-10,
        )
        filters = build_lr(result.x)
        success, message = bool(result.success), str(result.message)
    else:
        candidates = []
        for hp_count in range(hp_sections + 1):
            for lp_count in range(lp_sections + 1):
                total = hp_count + lp_count
                if total == 0:
                    error = (fit_measured - fit_target) * weights
                    candidates.append((float(np.sqrt(np.mean(error**2))), (), True, "No IIR sections required."))
                    continue

                initial, lower, upper = [], [], []
                for _ in range(hp_count):
                    initial.extend([math.log(hp_fc), math.log(1.0 / math.sqrt(2.0))])
                    lower.extend([math.log(max(10.0, hp_fc / 4.0)), math.log(0.30)])
                    upper.extend([math.log(min(sample_rate * 0.45, hp_fc * 4.0)), math.log(q_limit)])
                for _ in range(lp_count):
                    initial.extend([math.log(lp_fc), math.log(1.0 / math.sqrt(2.0))])
                    lower.extend([math.log(max(10.0, lp_fc / 4.0)), math.log(0.30)])
                    upper.extend([math.log(min(sample_rate * 0.45, lp_fc * 4.0)), math.log(q_limit)])

                def build_general(
                    parameters: np.ndarray,
                    highpass_count: int = hp_count,
                    lowpass_count: int = lp_count,
                ) -> tuple[Biquad, ...]:
                    sections = []
                    for index in range(highpass_count):
                        sections.append(high_pass(
                            sample_rate, float(np.exp(parameters[2 * index])),
                            float(np.exp(parameters[2 * index + 1])),
                        ))
                    offset = highpass_count * 2
                    for index in range(lowpass_count):
                        position = offset + index * 2
                        sections.append(low_pass(
                            sample_rate, float(np.exp(parameters[position])),
                            float(np.exp(parameters[position + 1])),
                        ))
                    return tuple(sections)

                def residual_general(parameters: np.ndarray) -> np.ndarray:
                    response = frequency_response(build_general(parameters), fit_f, sample_rate)
                    return (fit_measured + magnitude_db(response) - fit_target) * weights

                result = least_squares(
                    residual_general, np.asarray(initial),
                    bounds=(np.asarray(lower), np.asarray(upper)),
                    method="trf", max_nfev=2400, ftol=1e-10, xtol=1e-10, gtol=1e-10,
                )
                sections = build_general(result.x)
                score = float(np.sqrt(np.mean(residual_general(result.x) ** 2))) + 0.03 * total
                candidates.append((score, sections, bool(result.success), str(result.message)))
        _, filters, success, message = min(candidates, key=lambda item: item[0])

    full_response = frequency_response(filters, frequencies, sample_rate)
    predicted = measured + magnitude_db(full_response)
    fit_response = frequency_response(filters, fit_f, sample_rate)
    fit_error = normalized_measured[fit_mask] + magnitude_db(fit_response) - target_db[fit_mask]
    rms = float(np.sqrt(np.mean(fit_error**2)))
    return BandpassCrossoverSolution(
        highpass_frequency_hz=hp_fc, lowpass_frequency_hz=lp_fc,
        highpass_order=int(highpass_order), lowpass_order=int(lowpass_order),
        family=family, filters=tuple(filters), frequencies_hz=frequencies.copy(),
        target_db=target_db, predicted_db=predicted, error_rms_db=rms,
        success=success, message=message,
    )
