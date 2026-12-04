"""Application use case for evaluating a complete vendor-neutral DSP channel."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from awavesq.core.crossover import design_electrical_crossover
from awavesq.core.channel_response import (
    apply_channel_controls,
    cascade_group_delay_ms,
)
from awavesq.core.filters import (
    Biquad,
    all_pass,
    frequency_response,
    high_shelf,
    low_shelf,
    peaking_eq,
)
from awavesq.domain.dsp import DspChannelConfig


@dataclass(frozen=True, slots=True)
class DspChannelResponse:
    """Calculated channel transfer function and derived response metrics."""

    frequencies_hz: np.ndarray
    complex_response: np.ndarray
    magnitude_db: np.ndarray
    phase_rad: np.ndarray  # Wrapped phase in [-pi, pi].
    group_delay_ms: np.ndarray

    def __post_init__(self) -> None:
        arrays = {
            "frequencies_hz": np.float64,
            "complex_response": np.complex128,
            "magnitude_db": np.float64,
            "phase_rad": np.float64,
            "group_delay_ms": np.float64,
        }
        shape: tuple[int, ...] | None = None
        for name, dtype in arrays.items():
            values = np.array(getattr(self, name), dtype=dtype, copy=True)
            if values.ndim != 1:
                raise ValueError(f"{name} must be a one-dimensional array.")
            if shape is None:
                shape = values.shape
            elif values.shape != shape:
                raise ValueError("All DSP response arrays must have matching shapes.")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must contain only finite values.")
            values.setflags(write=False)
            object.__setattr__(self, name, values)


class CalculateDspChannelResponse:
    """Translate a domain DSP channel into stable IIR sections and evaluate it."""

    def execute(
        self,
        channel: DspChannelConfig,
        frequencies_hz: np.ndarray,
        sample_rate_hz: int,
    ) -> DspChannelResponse:
        if not isinstance(channel, DspChannelConfig):
            raise TypeError("channel must be a DspChannelConfig.")
        if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
            raise TypeError("sample_rate_hz must be an integer.")
        if sample_rate_hz < 8_000:
            raise ValueError("sample_rate_hz must be at least 8000 Hz.")

        raw_frequencies = np.asarray(frequencies_hz)
        if raw_frequencies.dtype.kind not in "iuf":
            raise TypeError("Frequency axis must contain real numeric values.")
        frequencies = np.asarray(raw_frequencies, dtype=np.float64)
        if frequencies.ndim != 1 or frequencies.size < 3:
            raise ValueError("At least three one-dimensional frequency samples are required.")
        if not np.all(np.isfinite(frequencies)) or np.any(frequencies < 0.0):
            raise ValueError("Frequency axis must contain finite non-negative values.")
        if np.any(np.diff(frequencies) <= 0.0):
            raise ValueError("Frequency axis must be strictly increasing.")
        if frequencies[-1] > sample_rate_hz / 2.0:
            raise ValueError("Frequency axis cannot exceed Nyquist.")

        sections: list[Biquad] = []
        for band in channel.eq_bands:
            sections.append(
                peaking_eq(sample_rate_hz, band.frequency_hz, band.gain_db, band.q)
            )
        for band in channel.shelf_bands:
            designer = low_shelf if band.filter_type == "low_shelf" else high_shelf
            sections.append(
                designer(sample_rate_hz, band.frequency_hz, band.gain_db, band.slope)
            )
        for band in channel.all_pass_bands:
            sections.append(all_pass(sample_rate_hz, band.frequency_hz, band.q))

        if channel.high_pass is not None:
            sections.extend(design_electrical_crossover(
                sample_rate_hz,
                channel.high_pass.frequency_hz,
                filter_type="high_pass",
                alignment=channel.high_pass.alignment,
                slope_db_oct=channel.high_pass.slope_db_oct,
            ))
        if channel.low_pass is not None:
            sections.extend(design_electrical_crossover(
                sample_rate_hz,
                channel.low_pass.frequency_hz,
                filter_type="low_pass",
                alignment=channel.low_pass.alignment,
                slope_db_oct=channel.low_pass.slope_db_oct,
            ))

        filter_response = frequency_response(tuple(sections), frequencies, sample_rate_hz)
        complete_response = apply_channel_controls(
            filter_response,
            frequencies,
            sample_rate_hz=sample_rate_hz,
            preamp_db=channel.preamp_db,
            delay_ms=channel.delay_ms,
            polarity_inverted=channel.polarity_inverted,
            phase_rotation_deg=channel.phase_rotation_deg,
        )
        magnitude = 20.0 * np.log10(np.maximum(np.abs(complete_response), 1e-8))
        phase = np.angle(complete_response)
        delay = cascade_group_delay_ms(
            tuple(sections),
            frequencies,
            sample_rate_hz,
            delay_ms=channel.delay_ms,
        )
        return DspChannelResponse(
            frequencies_hz=frequencies.copy(),
            complex_response=complete_response,
            magnitude_db=magnitude,
            phase_rad=phase,
            group_delay_ms=delay,
        )
