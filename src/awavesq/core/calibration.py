"""Validated microphone calibration curve, independent of file parsing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class CalibrationCurve:
    frequencies_hz: np.ndarray
    correction_db: np.ndarray
    source: str = ""

    def __post_init__(self) -> None:
        frequencies = np.array(self.frequencies_hz, dtype=np.float64, copy=True)
        correction = np.array(self.correction_db, dtype=np.float64, copy=True)
        if frequencies.ndim != 1 or correction.ndim != 1:
            raise ValueError("Calibration arrays must be one-dimensional.")
        if frequencies.size != correction.size or frequencies.size < 3:
            raise ValueError("Calibration requires at least three paired points.")
        if not np.all(np.isfinite(frequencies)) or not np.all(np.isfinite(correction)):
            raise ValueError("Calibration data must contain only finite values.")
        if np.any(frequencies <= 0) or np.any(np.diff(frequencies) <= 0):
            raise ValueError("Calibration frequencies must be positive and strictly increasing.")
        if np.any(np.abs(correction) > 30.0):
            raise ValueError("Calibration correction must remain within ±30 dB.")
        frequencies.setflags(write=False)
        correction.setflags(write=False)
        object.__setattr__(self, "frequencies_hz", frequencies)
        object.__setattr__(self, "correction_db", correction)

    @property
    def frequency_range(self) -> tuple[float, float]:
        return float(self.frequencies_hz[0]), float(self.frequencies_hz[-1])

    def correction_at(self, frequencies_hz: np.ndarray) -> np.ndarray:
        frequencies = np.asarray(frequencies_hz, dtype=np.float64)
        result = np.zeros_like(frequencies, dtype=np.float64)
        valid = np.isfinite(frequencies) & (frequencies > 0)
        result[valid] = np.interp(
            np.log(frequencies[valid]),
            np.log(self.frequencies_hz),
            self.correction_db,
            left=0.0,
            right=0.0,
        )
        return result
