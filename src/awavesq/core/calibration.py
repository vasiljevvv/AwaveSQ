"""Numerical microphone-correction model, independent of file loading."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CalibrationCurve:
    frequencies_hz: np.ndarray
    correction_db: np.ndarray
    source: str = ""

    @property
    def frequency_range(self) -> tuple[float, float]:
        return float(self.frequencies_hz[0]), float(self.frequencies_hz[-1])

    def correction_at(self, frequencies_hz: np.ndarray) -> np.ndarray:
        frequencies = np.asarray(frequencies_hz, dtype=float)
        result = np.zeros_like(frequencies, dtype=float)
        valid = frequencies > 0
        result[valid] = np.interp(
            np.log(frequencies[valid]),
            np.log(self.frequencies_hz),
            self.correction_db,
            left=0.0,
            right=0.0,
        )
        return result
