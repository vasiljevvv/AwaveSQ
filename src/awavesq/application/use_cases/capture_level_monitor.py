"""Capture-domain level statistics shared by MMM and Sweep acquisition."""

from __future__ import annotations

from dataclasses import dataclass
from math import log10

import numpy as np


@dataclass(frozen=True, slots=True)
class CaptureLevelMetrics:
    sample_count: int
    block_count: int
    peak_dbfs: float
    rms_dbfs: float
    headroom_db: float
    clipped_sample_count: int
    near_clipping_sample_count: int

    def __post_init__(self) -> None:
        if self.sample_count < 1 or self.block_count < 1:
            raise ValueError("Capture level metrics require at least one sample and block.")
        if not all(
            np.isfinite(value)
            for value in (self.peak_dbfs, self.rms_dbfs, self.headroom_db)
        ):
            raise ValueError("Capture level metrics must be finite.")
        if not 0 <= self.clipped_sample_count <= self.sample_count:
            raise ValueError("Clipped sample count is inconsistent.")
        if not self.clipped_sample_count <= self.near_clipping_sample_count <= self.sample_count:
            raise ValueError("Near-clipping sample count is inconsistent.")

    @property
    def clipped_fraction(self) -> float:
        return self.clipped_sample_count / self.sample_count

    @property
    def near_clipping_fraction(self) -> float:
        return self.near_clipping_sample_count / self.sample_count

    @property
    def passed(self) -> bool:
        return self.clipped_sample_count == 0


class CaptureLevelMonitor:
    """Accumulate peak/RMS and clipping evidence from successive mono ADC blocks."""

    def __init__(self, *, near_clipping_threshold_dbfs: float = -3.0) -> None:
        if not np.isfinite(near_clipping_threshold_dbfs) or not -24.0 <= near_clipping_threshold_dbfs < 0.0:
            raise ValueError("Near-clipping threshold must be finite and between -24 and 0 dBFS.")
        self._near_threshold = 10.0 ** (near_clipping_threshold_dbfs / 20.0)
        self._sample_count = 0
        self._block_count = 0
        self._peak = 0.0
        self._sum_squares = 0.0
        self._clipped = 0
        self._near_clipping = 0

    def update(self, samples: np.ndarray) -> None:
        values = np.asarray(samples, dtype=np.float64)
        if values.ndim != 1 or values.size < 1 or not np.isfinite(values).all():
            raise ValueError("Capture level monitor expects finite non-empty mono blocks.")
        absolute = np.abs(values)
        self._sample_count += int(values.size)
        self._block_count += 1
        self._peak = max(self._peak, float(np.max(absolute)))
        self._sum_squares += float(np.dot(values, values))
        self._clipped += int(np.count_nonzero(absolute >= 1.0))
        self._near_clipping += int(np.count_nonzero(absolute >= self._near_threshold))

    def metrics(self) -> CaptureLevelMetrics:
        if self._sample_count < 1:
            raise RuntimeError("No ADC samples have been observed.")
        peak_dbfs = 20.0 * log10(max(self._peak, 1e-12))
        rms = float(np.sqrt(self._sum_squares / self._sample_count))
        rms_dbfs = 20.0 * log10(max(rms, 1e-12))
        return CaptureLevelMetrics(
            sample_count=self._sample_count,
            block_count=self._block_count,
            peak_dbfs=peak_dbfs,
            rms_dbfs=rms_dbfs,
            headroom_db=-peak_dbfs,
            clipped_sample_count=self._clipped,
            near_clipping_sample_count=self._near_clipping,
        )
