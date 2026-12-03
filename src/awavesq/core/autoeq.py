"""Constrained, deterministic RBJ parametric AutoEQ optimizer."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from awavesq.core.filters import Biquad, frequency_response, magnitude_db, peaking_eq
from awavesq.core.target_curves import TargetCurve, interpolate_target


class AutoEqConfig(Protocol):
    sample_rate_hz: int
    frequency_min_hz: float
    frequency_max_hz: float
    max_filters: int
    max_boost_db: float
    max_cut_db: float
    q_min: float
    q_max: float
    smoothing_octaves: float
    min_improvement_db: float
    stop_error_db: float
    min_filter_spacing_octaves: float
    max_nfev: int


@dataclass(frozen=True, slots=True)
class _DefaultAutoEqConfig:
    sample_rate_hz: int = 48_000
    frequency_min_hz: float = 25.0
    frequency_max_hz: float = 18_000.0
    max_filters: int = 31
    max_boost_db: float = 3.0
    max_cut_db: float = 12.0
    q_min: float = 0.5
    q_max: float = 8.0
    smoothing_octaves: float = 1.0 / 12.0
    min_improvement_db: float = 0.02
    stop_error_db: float = 0.5
    min_filter_spacing_octaves: float = 1.0 / 12.0
    max_nfev: int = 120


_DEFAULT_SETTINGS = _DefaultAutoEqConfig()


@dataclass(frozen=True, slots=True)
class AutoEqFilter:
    frequency_hz: float
    gain_db: float
    q: float
    coefficients: Biquad


@dataclass(frozen=True, slots=True)
class AutoEqResult:
    frequencies_hz: np.ndarray
    measured_smoothed_db: np.ndarray
    target_db: np.ndarray
    corrected_db: np.ndarray
    residual_db: np.ndarray
    filters: tuple[AutoEqFilter, ...]
    initial_rms_error_db: float
    final_rms_error_db: float
    converged: bool
    optimizer_evaluations: int

    def __post_init__(self) -> None:
        for name in (
            "frequencies_hz", "measured_smoothed_db", "target_db",
            "corrected_db", "residual_db",
        ):
            values = np.array(getattr(self, name), dtype=np.float64, copy=True)
            values.setflags(write=False)
            object.__setattr__(self, name, values)


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def design_auto_eq(
    frequencies_hz: np.ndarray,
    measured_response_db: np.ndarray,
    target: TargetCurve,
    settings: AutoEqConfig | None = None,
) -> AutoEqResult:
    """Fit up to 31 bounded RBJ peaking filters to a target response.

    The input is sampled on a strictly increasing frequency axis. Work is
    performed on a uniform logarithmic grid; target extrapolation is forbidden.
    Positive gain is limited conservatively by default to avoid attempting to
    fill deep acoustic cancellations.
    """
    if settings is None:
        settings = _DEFAULT_SETTINGS
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    measured = np.asarray(measured_response_db, dtype=np.float64)
    if frequencies.ndim != 1 or measured.ndim != 1 or frequencies.shape != measured.shape:
        raise ValueError("Frequency axis and measured response must be paired one-dimensional arrays.")
    if frequencies.size < 16:
        raise ValueError("AutoEQ requires at least 16 measured frequency points.")
    if not np.all(np.isfinite(frequencies)) or not np.all(np.isfinite(measured)):
        raise ValueError("AutoEQ input contains NaN or Inf.")
    if np.any(frequencies <= 0) or np.any(np.diff(frequencies) <= 0):
        raise ValueError("AutoEQ frequencies must be positive and strictly increasing.")
    if np.any(np.abs(measured) > 160):
        raise ValueError("Measured response exceeds the supported ±160 dB range.")

    low = max(settings.frequency_min_hz, float(frequencies[0]))
    high = min(settings.frequency_max_hz, float(frequencies[-1]))
    if high <= low:
        raise ValueError("Measured response does not overlap the AutoEQ frequency range.")
    grid_size = min(4_096, max(512, int(frequencies.size)))
    grid = np.geomspace(low, high, grid_size)
    log_frequencies = np.log(frequencies)
    measured_grid = np.interp(np.log(grid), log_frequencies, measured)
    target_grid = interpolate_target(target, grid, allow_extrapolation=False)

    if settings.smoothing_octaves > 0:
        octave_step = float(np.log2(grid[1] / grid[0]))
        sigma = settings.smoothing_octaves / (2.354820045 * octave_step)
        measured_grid = gaussian_filter1d(measured_grid, sigma=sigma, mode="nearest")
        target_grid = gaussian_filter1d(target_grid, sigma=sigma, mode="nearest")

    initial_error = target_grid - measured_grid
    initial_rms = _rms(initial_error)
    accepted: list[AutoEqFilter] = []
    total_evaluations = 0
    current_params = np.empty(0, dtype=np.float64)
    current_corrected = measured_grid.copy()
    current_error = target_grid - current_corrected
    converged = initial_rms <= settings.stop_error_db

    def decode(parameters: np.ndarray) -> tuple[list[Biquad], np.ndarray]:
        sections: list[Biquad] = []
        for index in range(parameters.size // 3):
            center = 10.0 ** float(parameters[index * 3])
            gain = float(parameters[index * 3 + 1])
            quality = math.exp(float(parameters[index * 3 + 2]))
            sections.append(peaking_eq(settings.sample_rate_hz, center, gain, quality))
        if not sections:
            return sections, np.zeros(grid.size, dtype=np.float64)
        db = np.zeros(grid.size, dtype=np.float64)
        for section in sections:
            db += magnitude_db(frequency_response([section], grid, settings.sample_rate_hz))
        return sections, db

    while len(accepted) < settings.max_filters and not converged:
        candidate_mask = np.ones(grid.size, dtype=bool)
        for existing in accepted:
            candidate_mask &= (
                np.abs(np.log2(grid / existing.frequency_hz))
                > settings.min_filter_spacing_octaves
            )
        if not np.any(candidate_mask):
            break
        candidate_indices = np.flatnonzero(candidate_mask)
        candidate_index = int(candidate_indices[np.argmax(np.abs(current_error[candidate_mask]))])
        candidate_error = float(current_error[candidate_index])
        if abs(candidate_error) <= settings.stop_error_db:
            converged = True
            break

        center = float(grid[candidate_index])
        initial_gain = float(np.clip(
            candidate_error, -settings.max_cut_db, settings.max_boost_db
        ))
        seed = np.array(
            [math.log10(center), initial_gain, math.log(1.0)],
            dtype=np.float64,
        )
        trial = np.concatenate((current_params, seed))
        lower = np.tile(
            [math.log10(low), -settings.max_cut_db, math.log(settings.q_min)],
            len(accepted) + 1,
        )
        upper = np.tile(
            [math.log10(high), settings.max_boost_db, math.log(settings.q_max)],
            len(accepted) + 1,
        )

        def objective(parameters: np.ndarray) -> np.ndarray:
            _, eq_db = decode(parameters)
            gains = parameters[1::3]
            return np.concatenate((
                measured_grid + eq_db - target_grid,
                gains * 0.025,
            ))

        optimized = least_squares(
            objective,
            trial,
            bounds=(lower, upper),
            method="trf",
            loss="soft_l1",
            f_scale=1.0,
            max_nfev=settings.max_nfev,
            x_scale="jac",
        )
        total_evaluations += int(optimized.nfev)
        sections, eq_db = decode(optimized.x)
        trial_corrected = measured_grid + eq_db
        trial_error = target_grid - trial_corrected
        previous_rms = _rms(current_error)
        trial_rms = _rms(trial_error)
        if previous_rms - trial_rms < settings.min_improvement_db:
            break

        current_params = optimized.x
        current_corrected = trial_corrected
        current_error = trial_error
        accepted = [
            AutoEqFilter(
                frequency_hz=10.0 ** float(current_params[i * 3]),
                gain_db=float(current_params[i * 3 + 1]),
                q=math.exp(float(current_params[i * 3 + 2])),
                coefficients=sections[i],
            )
            for i in range(len(sections))
        ]
        converged = trial_rms <= settings.stop_error_db

    final_rms = _rms(target_grid - current_corrected)
    return AutoEqResult(
        frequencies_hz=grid,
        measured_smoothed_db=measured_grid,
        target_db=target_grid,
        corrected_db=current_corrected,
        residual_db=current_corrected - target_grid,
        filters=tuple(accepted),
        initial_rms_error_db=initial_rms,
        final_rms_error_db=final_rms,
        converged=converged,
        optimizer_evaluations=total_evaluations,
    )
