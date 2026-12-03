"""Vendor-neutral DSP profile models."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class DspEqBand:
    frequency_hz: float
    gain_db: float
    q: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.frequency_hz, self.gain_db, self.q)):
            raise ValueError("DSP EQ band values must be finite.")
        if self.frequency_hz <= 0 or not -24.0 <= self.gain_db <= 24.0:
            raise ValueError("DSP EQ frequency or gain is outside supported bounds.")
        if not 0.05 <= self.q <= 50.0:
            raise ValueError("DSP EQ Q must be in the range 0.05..50.")


@dataclass(frozen=True, slots=True)
class DspChannelConfig:
    channel_id: str
    preamp_db: float = 0.0
    delay_ms: float = 0.0
    polarity_inverted: bool = False
    eq_bands: tuple[DspEqBand, ...] = ()

    def __post_init__(self) -> None:
        if not self.channel_id.strip():
            raise ValueError("DSP channel_id cannot be empty.")
        if not math.isfinite(self.preamp_db) or not -60.0 <= self.preamp_db <= 12.0:
            raise ValueError("DSP preamp must be finite and in the range -60..12 dB.")
        if not math.isfinite(self.delay_ms) or not 0.0 <= self.delay_ms <= 100.0:
            raise ValueError("DSP delay must be finite and in the range 0..100 ms.")
        if len(self.eq_bands) > 31:
            raise ValueError("A DSP channel cannot contain more than 31 EQ bands.")


@dataclass(frozen=True, slots=True)
class DspProfile:
    name: str
    sample_rate_hz: int
    channels: tuple[DspChannelConfig, ...]
    schema_version: int = 1

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("DSP profile name cannot be empty.")
        if isinstance(self.sample_rate_hz, bool) or not isinstance(self.sample_rate_hz, int):
            raise TypeError("DSP sample rate must be an integer.")
        if self.sample_rate_hz < 8_000:
            raise ValueError("DSP sample rate must be at least 8000 Hz.")
        if self.schema_version != 1:
            raise ValueError("Unsupported DSP profile schema version.")
        if not self.channels:
            raise ValueError("DSP profile must contain at least one channel.")
        channel_ids = [channel.channel_id for channel in self.channels]
        if len(channel_ids) != len(set(channel_ids)):
            raise ValueError("DSP profile channel IDs must be unique.")
