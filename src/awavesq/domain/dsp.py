"""Vendor-neutral DSP profile models."""
from __future__ import annotations

from dataclasses import dataclass
import math


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True, slots=True)
class DspEqBand:
    frequency_hz: float
    gain_db: float
    q: float

    def __post_init__(self) -> None:
        if not all(_finite_number(value) for value in (self.frequency_hz, self.gain_db, self.q)):
            raise ValueError("DSP EQ band values must be finite numbers.")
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
        if not isinstance(self.channel_id, str) or not self.channel_id.strip():
            raise ValueError("DSP channel_id must be a non-empty string.")
        if not _finite_number(self.preamp_db) or not -60.0 <= self.preamp_db <= 12.0:
            raise ValueError("DSP preamp must be finite and in the range -60..12 dB.")
        if not _finite_number(self.delay_ms) or not 0.0 <= self.delay_ms <= 100.0:
            raise ValueError("DSP delay must be finite and in the range 0..100 ms.")
        if not isinstance(self.polarity_inverted, bool):
            raise TypeError("DSP polarity_inverted must be a boolean.")
        if not isinstance(self.eq_bands, tuple) or not all(
            isinstance(band, DspEqBand) for band in self.eq_bands
        ):
            raise TypeError("DSP eq_bands must be a tuple of DspEqBand values.")
        if len(self.eq_bands) > 31:
            raise ValueError("A DSP channel cannot contain more than 31 EQ bands.")


@dataclass(frozen=True, slots=True)
class DspProfile:
    name: str
    sample_rate_hz: int
    channels: tuple[DspChannelConfig, ...]
    schema_version: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("DSP profile name must be a non-empty string.")
        if isinstance(self.sample_rate_hz, bool) or not isinstance(self.sample_rate_hz, int):
            raise TypeError("DSP sample rate must be an integer.")
        if self.sample_rate_hz < 8_000:
            raise ValueError("DSP sample rate must be at least 8000 Hz.")
        if isinstance(self.schema_version, bool) or not isinstance(self.schema_version, int):
            raise TypeError("DSP profile schema version must be an integer.")
        if self.schema_version != 1:
            raise ValueError("Unsupported DSP profile schema version.")
        if not isinstance(self.channels, tuple) or not self.channels or not all(
            isinstance(channel, DspChannelConfig) for channel in self.channels
        ):
            raise ValueError("DSP profile channels must be a non-empty tuple of channel configs.")
        channel_ids = [channel.channel_id for channel in self.channels]
        if len(channel_ids) != len(set(channel_ids)):
            raise ValueError("DSP profile channel IDs must be unique.")
