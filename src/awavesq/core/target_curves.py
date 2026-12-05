"""Target-curve data and interpolation on a logarithmic frequency axis."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class TargetCurve:
    frequencies_hz: np.ndarray
    levels_db: np.ndarray
    name: str = "Custom"

    def __post_init__(self) -> None:
        frequencies = np.array(self.frequencies_hz, dtype=np.float64, copy=True)
        levels = np.array(self.levels_db, dtype=np.float64, copy=True)
        if frequencies.ndim != 1 or levels.ndim != 1:
            raise ValueError("Target curve arrays must be one-dimensional.")
        if frequencies.size != levels.size or frequencies.size < 2:
            raise ValueError("Target curve requires at least two paired points.")
        if not np.all(np.isfinite(frequencies)) or not np.all(np.isfinite(levels)):
            raise ValueError("Target curve values must be finite.")
        if np.any(frequencies <= 0) or np.any(np.diff(frequencies) <= 0):
            raise ValueError("Target frequencies must be positive and strictly increasing.")
        if np.any(np.abs(levels) > 100.0):
            raise ValueError("Target levels outside ±100 dB are not supported.")
        frequencies.setflags(write=False)
        levels.setflags(write=False)
        object.__setattr__(self, "frequencies_hz", frequencies)
        object.__setattr__(self, "levels_db", levels)

    @property
    def frequency_range(self) -> tuple[float, float]:
        return float(self.frequencies_hz[0]), float(self.frequencies_hz[-1])


def interpolate_target(
    target: TargetCurve,
    frequencies_hz: np.ndarray,
    *,
    allow_extrapolation: bool = False,
) -> np.ndarray:
    """Interpolate target level in log-frequency; extrapolation is opt-in."""
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    if frequencies.ndim != 1 or not np.all(np.isfinite(frequencies)):
        raise ValueError("Requested frequencies must be a finite one-dimensional array.")
    if np.any(frequencies <= 0):
        raise ValueError("Requested frequencies must be positive.")
    low, high = target.frequency_range
    if not allow_extrapolation and np.any((frequencies < low) | (frequencies > high)):
        raise ValueError(f"Requested frequency lies outside target range {low:g}..{high:g} Hz.")
    return np.interp(
        np.log(frequencies),
        np.log(target.frequencies_hz),
        target.levels_db,
        left=target.levels_db[0] if allow_extrapolation else np.nan,
        right=target.levels_db[-1] if allow_extrapolation else np.nan,
    )
