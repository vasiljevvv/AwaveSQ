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
    peak_boost_db: float
    recommended_preamp_db: float
    converged: bool
    optimizer_evaluations: int
    valid_mask: np.ndarray | None = None
    confidence_weights: np.ndarray | None = None
    cancellation_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        for name in (
            "frequencies_hz", "measured_smoothed_db", "target_db",
            "corrected_db", "residual_db",
        ):
            values = np.array(getattr(self, name), dtype=np.float64, copy=True)
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        arrays = (
            self.frequencies_hz, self.measured_smoothed_db, self.target_db,
            self.corrected_db, self.residual_db,
        )
        if any(values.ndim != 1 for values in arrays) or len({values.shape for values in arrays}) != 1:
            raise ValueError("AutoEQ result traces must be paired one-dimensional arrays.")
        if (
            not np.all(np.isfinite(self.frequencies_hz))
            or np.any(self.frequencies_hz <= 0.0)
            or np.any(np.diff(self.frequencies_hz) <= 0.0)
        ):
            raise ValueError("AutoEQ result frequencies must be positive, finite and strictly increasing.")
        if self.valid_mask is not None:
            raw_mask = np.asarray(self.valid_mask)
            if raw_mask.dtype.kind != "b":
                raise TypeError("AutoEQ result validity mask must contain booleans.")
            mask = np.array(raw_mask, dtype=bool, copy=True)
            if mask.shape != self.frequencies_hz.shape:
                raise ValueError("AutoEQ result validity mask must match the frequency axis.")
            mask.setflags(write=False)
            object.__setattr__(self, "valid_mask", mask)
        if self.cancellation_mask is not None:
            raw_cancellations = np.asarray(self.cancellation_mask)
            if raw_cancellations.dtype.kind != "b":
                raise TypeError("AutoEQ cancellation mask must contain booleans.")
            cancellations = np.array(raw_cancellations, dtype=bool, copy=True)
            if cancellations.shape != self.frequencies_hz.shape:
                raise ValueError("AutoEQ cancellation mask must match the frequency axis.")
            if self.valid_mask is not None and np.any(cancellations & ~self.valid_mask):
                raise ValueError("AutoEQ cancellation mask must be a subset of valid measurements.")
            cancellations.setflags(write=False)
            object.__setattr__(self, "cancellation_mask", cancellations)
        if self.confidence_weights is not None:
            weights = np.array(self.confidence_weights, dtype=np.float64, copy=True)
            if (
                weights.shape != self.frequencies_hz.shape
                or not np.all(np.isfinite(weights))
                or np.any(weights < 0.0)
                or np.any(weights > 1.0)
            ):
                raise ValueError("AutoEQ result confidence weights must match the frequency axis and be in 0..1.")
            weights.setflags(write=False)
            object.__setattr__(self, "confidence_weights", weights)


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _weighted_rms(values: np.ndarray, weights: np.ndarray) -> float:
    total_weight = float(np.sum(weights))
    if total_weight <= 0.0:
        raise ValueError("AutoEQ has no positively weighted valid measurement points.")
    return float(np.sqrt(np.sum(np.square(values) * weights) / total_weight))


def _detect_narrow_cancellations(
    frequencies_hz: np.ndarray,
    measured_db: np.ndarray,
    valid_mask: np.ndarray,
    *,
    depth_threshold_db: float = 2.0,
    maximum_width_octaves: float = 1.0 / 3.0,
) -> np.ndarray:
    """Identify deep, narrow dips that should not drive positive EQ boosts."""
    cancellation = np.zeros(frequencies_hz.shape, dtype=bool)
    if frequencies_hz.size < 3:
        return cancellation
    octave_step = float(np.log2(frequencies_hz[1] / frequencies_hz[0]))
    sigma = (1.0 / 6.0) / (2.354820045 * octave_step)
    edges = np.diff(np.concatenate(([False], valid_mask, [False])).astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    for start, end in zip(starts, ends, strict=True):
        if end - start < 3:
            continue
        segment = measured_db[start:end]
        envelope = gaussian_filter1d(segment, sigma=max(1.0, sigma), mode="nearest")
        dips = (envelope - segment) >= depth_threshold_db
        dip_edges = np.diff(np.concatenate(([False], dips, [False])).astype(np.int8))
        dip_starts = np.flatnonzero(dip_edges == 1)
        dip_ends = np.flatnonzero(dip_edges == -1)
        for dip_start, dip_end in zip(dip_starts, dip_ends, strict=True):
            width_octaves = (dip_end - dip_start) * octave_step
            if width_octaves <= maximum_width_octaves:
                cancellation[start + dip_start:start + dip_end] = True
    return cancellation


def design_auto_eq(
    frequencies_hz: np.ndarray,
    measured_response_db: np.ndarray,
    target: TargetCurve,
    settings: AutoEqConfig | None = None,
    valid_mask: np.ndarray | None = None,
    confidence_weights: np.ndarray | None = None,
) -> AutoEqResult:
    """Fit up to 31 bounded RBJ peaking filters to a target response.

    The input is sampled on a strictly increasing frequency axis. Work is
    performed on a uniform logarithmic grid; target extrapolation is forbidden.
    Positive gain is limited conservatively by default to avoid attempting to
    fill deep acoustic cancellations.
    """
    if settings is None:
        settings = _DEFAULT_SETTINGS
    if isinstance(settings.sample_rate_hz, bool) or not isinstance(settings.sample_rate_hz, int):
        raise TypeError("AutoEQ sample_rate_hz must be an integer.")
    if settings.sample_rate_hz < 8_000:
        raise ValueError("AutoEQ sample rate must be at least 8000 Hz.")
    if isinstance(settings.max_filters, bool) or not isinstance(settings.max_filters, int):
        raise TypeError("AutoEQ max_filters must be an integer.")
    if not 1 <= settings.max_filters <= 31:
        raise ValueError("AutoEQ max_filters must be in the range 1..31.")
    numeric_settings = (
        settings.frequency_min_hz, settings.frequency_max_hz, settings.max_boost_db,
        settings.max_cut_db, settings.q_min, settings.q_max, settings.smoothing_octaves,
        settings.min_improvement_db, settings.stop_error_db,
        settings.min_filter_spacing_octaves,
    )
    if any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        for value in numeric_settings
    ):
        raise TypeError("AutoEQ configuration values must be real numeric values.")
    if not all(math.isfinite(value) for value in numeric_settings):
        raise ValueError("AutoEQ configuration values must be finite.")
    if not 0 < settings.frequency_min_hz < settings.frequency_max_hz < settings.sample_rate_hz / 2:
        raise ValueError("AutoEQ frequency range must be ordered and below Nyquist.")
    if not 0 < settings.max_boost_db <= 12 or not 0 < settings.max_cut_db <= 24:
        raise ValueError("AutoEQ boost/cut bounds are outside supported limits.")
    if not 0 < settings.q_min < settings.q_max <= 20:
        raise ValueError("AutoEQ Q bounds are invalid.")
    if not 0 <= settings.smoothing_octaves <= 1:
        raise ValueError("AutoEQ smoothing must be in the range 0..1 octave.")
    if isinstance(settings.max_nfev, bool) or not isinstance(settings.max_nfev, int):
        raise TypeError("AutoEQ max_nfev must be an integer.")
    if not 10 <= settings.max_nfev <= 2_000:
        raise ValueError("AutoEQ max_nfev must be in the range 10..2000.")
    if not 0 <= settings.min_improvement_db <= 2 or not 0 <= settings.stop_error_db <= 12:
        raise ValueError("AutoEQ stopping thresholds are outside supported bounds.")
    if not 0 < settings.min_filter_spacing_octaves <= 2:
        raise ValueError("AutoEQ minimum filter spacing must be in the range 0..2 octaves.")
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    measured = np.asarray(measured_response_db, dtype=np.float64)
    if frequencies.ndim != 1 or measured.ndim != 1 or frequencies.shape != measured.shape:
        raise ValueError("Frequency axis and measured response must be paired one-dimensional arrays.")
    if frequencies.size < 16:
        raise ValueError("AutoEQ requires at least 16 measured frequency points.")
    if not np.all(np.isfinite(frequencies)):
        raise ValueError("AutoEQ frequency axis contains NaN or Inf.")
    if np.any(frequencies <= 0) or np.any(np.diff(frequencies) <= 0):
        raise ValueError("AutoEQ frequencies must be positive and strictly increasing.")
    if valid_mask is None:
        source_valid = np.ones(frequencies.size, dtype=bool)
    else:
        raw_mask = np.asarray(valid_mask)
        if raw_mask.dtype.kind != "b" or raw_mask.ndim != 1 or raw_mask.shape != frequencies.shape:
            raise ValueError("AutoEQ valid_mask must be a boolean array matching the frequency axis.")
        source_valid = raw_mask.astype(bool, copy=True)
    if not np.all(np.isfinite(measured[source_valid])):
        raise ValueError("AutoEQ valid measured response contains NaN or Inf.")
    measured = measured.copy()
    measured[~source_valid] = 0.0
    if np.any(np.abs(measured[source_valid]) > 160):
        raise ValueError("Measured response exceeds the supported ±160 dB range.")

    low = max(settings.frequency_min_hz, float(frequencies[0]))
    high = min(settings.frequency_max_hz, float(frequencies[-1]))
    if high <= low:
        raise ValueError("Measured response does not overlap the AutoEQ frequency range.")
    if np.count_nonzero(source_valid) < 16:
        raise ValueError("AutoEQ requires at least 16 valid measured frequency points.")
    if confidence_weights is None:
        source_weights = np.ones(frequencies.size, dtype=np.float64)
    else:
        raw_weights = np.asarray(confidence_weights)
        if raw_weights.dtype.kind not in "iuf":
            raise TypeError("AutoEQ confidence_weights must contain real numeric values.")
        source_weights = np.asarray(raw_weights, dtype=np.float64)
        if source_weights.ndim != 1 or source_weights.shape != frequencies.shape:
            raise ValueError("AutoEQ confidence_weights must match the frequency axis.")
        if not np.all(np.isfinite(source_weights)) or np.any(source_weights < 0.0) or np.any(source_weights > 1.0):
            raise ValueError("AutoEQ confidence weights must be finite values in the range 0..1.")
        source_weights = source_weights.copy()
    source_valid &= source_weights > 0.0
    if np.count_nonzero(source_valid) < 16:
        raise ValueError("AutoEQ requires at least 16 valid positively weighted points.")
    grid_size = min(4_096, max(512, int(frequencies.size)))
    grid = np.geomspace(low, high, grid_size)
    log_frequencies = np.log(frequencies)
    log_grid = np.log(grid)
    measured_grid = np.interp(
        log_grid, log_frequencies[source_valid], measured[source_valid]
    )
    grid_valid = np.interp(
        log_grid, log_frequencies, source_valid.astype(np.float64)
    ) >= 0.999999
    grid_weights = np.interp(log_grid, log_frequencies, source_weights)
    grid_weights[~grid_valid] = 0.0
    if np.count_nonzero(grid_valid) < 16:
        raise ValueError("AutoEQ valid measurement regions do not cover enough of the requested range.")
    target_grid = interpolate_target(target, grid, allow_extrapolation=False)

    if settings.smoothing_octaves > 0:
        octave_step = float(np.log2(grid[1] / grid[0]))
        sigma = settings.smoothing_octaves / (2.354820045 * octave_step)
        edges = np.diff(np.concatenate(([False], grid_valid, [False])).astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        for start, end in zip(starts, ends, strict=True):
            if end - start > 1:
                # Smoothing is a measurement-noise treatment only. The
                # target curve is an intentional design reference and must
                # remain unchanged; smoothing it would silently alter the
                # user's requested tonal balance.
                measured_grid[start:end] = gaussian_filter1d(
                    measured_grid[start:end], sigma=sigma, mode="nearest"
                )

    cancellation_mask = _detect_narrow_cancellations(grid, measured_grid, grid_valid)
    fit_mask = grid_valid & ~cancellation_mask
    if np.count_nonzero(fit_mask) < 16:
        raise ValueError(
            "AutoEQ отклонён: после исключения узких акустических провалов "
            "осталось менее 16 пригодных частотных точек."
        )
    cancellation_frequencies = grid[cancellation_mask]
    cancellation_distance_octaves = np.full(grid.shape, np.inf, dtype=np.float64)
    if cancellation_frequencies.size:
        cancellation_log = np.log2(cancellation_frequencies)
        grid_log = np.log2(grid)
        right = np.clip(np.searchsorted(cancellation_log, grid_log), 0, cancellation_log.size - 1)
        left = np.clip(right - 1, 0, cancellation_log.size - 1)
        cancellation_distance_octaves = np.minimum(
            np.abs(grid_log - cancellation_log[left]),
            np.abs(grid_log - cancellation_log[right]),
        )
    cancellation_influence_grid = np.clip(
        1.0 - cancellation_distance_octaves / (1.0 / 6.0),
        0.0,
        1.0,
    )

    initial_error = target_grid - measured_grid
    initial_rms = _weighted_rms(initial_error[fit_mask], grid_weights[fit_mask])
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
        candidate_mask = fit_mask.copy()
        if cancellation_frequencies.size:
            candidate_mask &= cancellation_distance_octaves > (1.0 / 6.0)
        for existing in accepted:
            candidate_mask &= (
                np.abs(np.log2(grid / existing.frequency_hz))
                > settings.min_filter_spacing_octaves
            )
        if not np.any(candidate_mask):
            break
        candidate_indices = np.flatnonzero(candidate_mask)
        weighted_candidate_error = (
            np.abs(current_error[candidate_mask])
            * np.sqrt(grid_weights[candidate_mask])
        )
        candidate_index = int(candidate_indices[np.argmax(weighted_candidate_error)])
        candidate_error = float(current_error[candidate_index])
        if abs(candidate_error) <= settings.stop_error_db:
            converged = True
            break

        center = float(grid[candidate_index])
        initial_gain = float(np.clip(
            candidate_error, -settings.max_cut_db, settings.max_boost_db
        ))
        initial_q = float(np.clip(1.0, settings.q_min, settings.q_max))
        seed = np.array(
            [math.log10(center), initial_gain, math.log(initial_q)],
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
            log_q = parameters[2::3]
            centers_log10 = parameters[0::3]
            separation_penalties: list[float] = []
            minimum_spacing_log10 = settings.min_filter_spacing_octaves * math.log10(2.0)
            for first in range(centers_log10.size):
                for second in range(first + 1, centers_log10.size):
                    distance = abs(float(centers_log10[first] - centers_log10[second]))
                    separation_penalties.append(
                        max(0.0, minimum_spacing_log10 - distance) * 30.0
                    )
            q_penalty = np.maximum(0.0, log_q - math.log(4.0)) * 0.05
            cancellation_penalties: list[float] = []
            if cancellation_frequencies.size:
                for center_log10, gain in zip(centers_log10, gains, strict=True):
                    influence = float(np.interp(
                        float(center_log10),
                        np.log10(grid),
                        cancellation_influence_grid,
                    ))
                    cancellation_penalties.append(
                        max(0.0, float(gain)) * influence * 25.0
                    )
            return np.concatenate((
                (measured_grid + eq_db - target_grid)[fit_mask]
                * np.sqrt(grid_weights[fit_mask]),
                gains * 0.025,
                q_penalty,
                np.asarray(separation_penalties, dtype=np.float64),
                np.asarray(cancellation_penalties, dtype=np.float64),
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
        accepted_parameters = np.array(optimized.x, dtype=np.float64, copy=True)
        if cancellation_frequencies.size:
            parameter_rows = accepted_parameters.reshape(-1, 3)
            for row in parameter_rows:
                if row[1] <= 0.0:
                    continue
                influence = float(np.interp(
                    float(row[0]),
                    np.log10(grid),
                    cancellation_influence_grid,
                ))
                if influence > 0.0:
                    # This is a hard safety boundary in addition to the
                    # optimizer penalty: never retain positive gain centred
                    # inside the exclusion halo around a detected null.
                    row[1] = 0.0
            keep = np.abs(parameter_rows[:, 1]) > 1e-6
            accepted_parameters = parameter_rows[keep].reshape(-1).copy()
        sections, eq_db = decode(accepted_parameters)
        trial_corrected = measured_grid + eq_db
        trial_error = target_grid - trial_corrected
        previous_rms = _weighted_rms(current_error[fit_mask], grid_weights[fit_mask])
        trial_rms = _weighted_rms(trial_error[fit_mask], grid_weights[fit_mask])
        if previous_rms - trial_rms < settings.min_improvement_db:
            break

        current_params = accepted_parameters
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

    final_rms = _weighted_rms(
        (target_grid - current_corrected)[fit_mask], grid_weights[fit_mask]
    )
    # Headroom must cover the actual cascade response, not only optimizer-grid
    # samples. Include every section center explicitly and oversample densely
    # so a narrow peak between optimizer bins cannot be missed.
    if accepted:
        headroom_grid = np.geomspace(low, high, 65_536)
        section_centers = np.asarray(
            [item.frequency_hz for item in accepted], dtype=np.float64
        )
        headroom_grid = np.unique(np.concatenate((headroom_grid, section_centers)))
        cascade_response = frequency_response(
            tuple(item.coefficients for item in accepted),
            headroom_grid,
            settings.sample_rate_hz,
        )
        peak_boost = max(0.0, float(np.max(magnitude_db(cascade_response))))
    else:
        peak_boost = 0.0
    measured_output = measured_grid.copy()
    corrected_output = current_corrected.copy()
    residual_output = current_corrected - target_grid
    measured_output[~grid_valid] = np.nan
    corrected_output[~grid_valid] = np.nan
    residual_output[~grid_valid] = np.nan
    return AutoEqResult(
        frequencies_hz=grid,
        measured_smoothed_db=measured_output,
        target_db=target_grid,
        corrected_db=corrected_output,
        residual_db=residual_output,
        filters=tuple(accepted),
        initial_rms_error_db=initial_rms,
        final_rms_error_db=final_rms,
        peak_boost_db=peak_boost,
        recommended_preamp_db=-peak_boost,
        converged=converged,
        optimizer_evaluations=total_evaluations,
        valid_mask=grid_valid,
        confidence_weights=grid_weights,
        cancellation_mask=cancellation_mask,
    )
