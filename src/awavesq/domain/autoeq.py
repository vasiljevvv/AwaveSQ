"""AutoEQ optimizer constraints and bounds."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class AutoEqSettings:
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

    def __post_init__(self) -> None:
        if isinstance(self.sample_rate_hz, bool) or not isinstance(self.sample_rate_hz, int):
            raise TypeError("sample_rate_hz must be an integer.")
        if self.sample_rate_hz < 8_000:
            raise ValueError("sample_rate_hz must be at least 8000.")
        real_settings = (
            self.frequency_min_hz, self.frequency_max_hz, self.max_boost_db,
            self.max_cut_db, self.q_min, self.q_max, self.smoothing_octaves,
            self.min_improvement_db, self.stop_error_db,
            self.min_filter_spacing_octaves,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in real_settings
        ):
            raise TypeError("AutoEQ numeric settings must be real numbers, not booleans.")
        if not 0 < self.frequency_min_hz < self.frequency_max_hz < self.sample_rate_hz / 2:
            raise ValueError("AutoEQ frequency range must be ordered and below Nyquist.")
        if isinstance(self.max_filters, bool) or not isinstance(self.max_filters, int):
            raise TypeError("max_filters must be an integer.")
        if not 1 <= self.max_filters <= 31:
            raise ValueError("max_filters must be in the range 1..31.")
        finite = (
            self.max_boost_db, self.max_cut_db, self.q_min, self.q_max,
            self.smoothing_octaves, self.min_improvement_db, self.stop_error_db,
            self.min_filter_spacing_octaves,
        )
        if not all(math.isfinite(value) for value in finite):
            raise ValueError("AutoEQ settings must be finite.")
        if not 0 < self.max_boost_db <= 12 or not 0 < self.max_cut_db <= 24:
            raise ValueError("AutoEQ boost/cut limits are outside supported bounds.")
        if not 0.2 <= self.q_min < self.q_max <= 20:
            raise ValueError("AutoEQ Q limits must satisfy 0.2 <= q_min < q_max <= 20.")
        if not 0 <= self.smoothing_octaves <= 1:
            raise ValueError("smoothing_octaves must be in the range 0..1.")
        if not 0 <= self.min_improvement_db <= 2 or not 0 <= self.stop_error_db <= 12:
            raise ValueError("AutoEQ stopping thresholds are outside supported bounds.")
        if not 0 < self.min_filter_spacing_octaves <= 2:
            raise ValueError("min_filter_spacing_octaves must be in the range 0..2.")
        if isinstance(self.max_nfev, bool) or not isinstance(self.max_nfev, int):
            raise TypeError("max_nfev must be an integer.")
        if not 10 <= self.max_nfev <= 2_000:
            raise ValueError("max_nfev must be in the range 10..2000.")
