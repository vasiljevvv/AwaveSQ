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
class DspShelfBand:
    filter_type: str
    frequency_hz: float
    gain_db: float
    slope: float = 1.0

    def __post_init__(self) -> None:
        if self.filter_type not in ("low_shelf", "high_shelf"):
            raise ValueError("DSP shelf filter_type must be low_shelf or high_shelf.")
        if not all(
            _finite_number(value)
            for value in (self.frequency_hz, self.gain_db, self.slope)
        ):
            raise ValueError("DSP shelf values must be finite numbers.")
        if self.frequency_hz <= 0 or not -24.0 <= self.gain_db <= 24.0:
            raise ValueError("DSP shelf frequency or gain is outside supported bounds.")
        if not 0.1 <= self.slope <= 1.0:
            raise ValueError("DSP shelf slope S must be in the range 0.1..1.0.")


@dataclass(frozen=True, slots=True)
class DspAllPassBand:
    frequency_hz: float
    q: float

    def __post_init__(self) -> None:
        if not all(_finite_number(value) for value in (self.frequency_hz, self.q)):
            raise ValueError("DSP all-pass values must be finite numbers.")
        if self.frequency_hz <= 0 or not 0.05 <= self.q <= 50.0:
            raise ValueError("DSP all-pass frequency or Q is outside supported bounds.")




@dataclass(frozen=True, slots=True)
class DspCrossoverFilter:
    """One electrical HPF or LPF stage in a vendor-neutral DSP model.

    The generic engine can calculate 6..48 dB/octave. A device adapter must
    separately constrain this range to the exact hardware capabilities.
    """

    filter_type: str
    frequency_hz: float
    alignment: str = "butterworth"
    slope_db_oct: int = 24

    def __post_init__(self) -> None:
        if self.filter_type not in ("high_pass", "low_pass"):
            raise ValueError("Crossover filter_type must be high_pass or low_pass.")
        if not _finite_number(self.frequency_hz) or self.frequency_hz <= 0.0:
            raise ValueError("Crossover frequency must be finite and positive.")
        if self.alignment not in ("butterworth", "bessel", "linkwitz_riley"):
            raise ValueError("Crossover alignment must be butterworth, bessel or linkwitz_riley.")
        if (
            isinstance(self.slope_db_oct, bool)
            or not isinstance(self.slope_db_oct, int)
            or self.slope_db_oct not in (6, 12, 18, 24, 30, 36, 42, 48)
        ):
            raise ValueError("Crossover slope must be one of 6, 12, 18, 24, 30, 36, 42 or 48 dB/oct.")
        if self.alignment == "linkwitz_riley" and self.slope_db_oct not in (12, 24, 36, 48):
            raise ValueError("Linkwitz-Riley crossover slopes must be even order: 12, 24, 36 or 48 dB/oct.")


@dataclass(frozen=True, slots=True)
class DspDeviceCapabilities:
    """Verified hardware limits for one DSP device family."""

    device_id: str
    crossover_modes: tuple[str, ...]
    crossover_families: tuple[str, ...]
    crossover_slopes_db_oct: tuple[int, ...]
    crossover_frequency_min_hz: float
    crossover_frequency_max_hz: float
    crossover_frequency_steps: int
    delay_max_ms: float

    def __post_init__(self) -> None:
        if not self.device_id.strip():
            raise ValueError("DSP device_id must not be empty.")
        if not self.crossover_modes or any(
            mode not in ("full", "high_pass", "low_pass", "band_pass")
            for mode in self.crossover_modes
        ):
            raise ValueError("Unsupported crossover mode in device capabilities.")
        if not self.crossover_families or any(
            family not in ("butterworth", "bessel", "linkwitz_riley")
            for family in self.crossover_families
        ):
            raise ValueError("Unsupported crossover family in device capabilities.")
        if not self.crossover_slopes_db_oct or any(
            slope not in (6, 12, 18, 24, 30, 36, 42, 48)
            for slope in self.crossover_slopes_db_oct
        ):
            raise ValueError("Unsupported crossover slope in device capabilities.")
        if (
            not _finite_number(self.crossover_frequency_min_hz)
            or not _finite_number(self.crossover_frequency_max_hz)
            or self.crossover_frequency_min_hz <= 0
            or self.crossover_frequency_min_hz >= self.crossover_frequency_max_hz
        ):
            raise ValueError("Invalid crossover frequency range.")
        if (
            isinstance(self.crossover_frequency_steps, bool)
            or not isinstance(self.crossover_frequency_steps, int)
            or self.crossover_frequency_steps < 2
        ):
            raise ValueError("Crossover frequency steps must be at least two.")
        if not _finite_number(self.delay_max_ms) or self.delay_max_ms <= 0:
            raise ValueError("Device delay maximum must be finite and positive.")

    def validate_filter(self, crossover: DspCrossoverFilter) -> None:
        if crossover.filter_type not in ("high_pass", "low_pass"):
            raise ValueError("Device supports only HPF and LPF filter stages.")
        if crossover.alignment not in self.crossover_families:
            raise ValueError(f"{self.device_id} does not support {crossover.alignment}.")
        if crossover.slope_db_oct not in self.crossover_slopes_db_oct:
            raise ValueError(
                f"{self.device_id} does not support {crossover.slope_db_oct} dB/oct."
            )
        if not (
            self.crossover_frequency_min_hz
            <= crossover.frequency_hz
            <= self.crossover_frequency_max_hz
        ):
            raise ValueError(
                f"{self.device_id} crossover frequency must be within "
                f"{self.crossover_frequency_min_hz:g}..{self.crossover_frequency_max_hz:g} Hz."
            )

    def validate_channel(self, channel: DspChannelConfig) -> None:
        if channel.high_pass is None and channel.low_pass is None:
            mode = "full"
        elif channel.high_pass is not None and channel.low_pass is not None:
            mode = "band_pass"
        elif channel.high_pass is not None:
            mode = "high_pass"
        else:
            mode = "low_pass"
        if mode not in self.crossover_modes:
            raise ValueError(f"{self.device_id} does not support {mode} crossover mode.")
        if channel.delay_ms > self.delay_max_ms:
            raise ValueError(
                f"{self.device_id} delay must not exceed {self.delay_max_ms:g} ms."
            )
        if channel.high_pass is not None:
            self.validate_filter(channel.high_pass)
        if channel.low_pass is not None:
            self.validate_filter(channel.low_pass)



AWAVE_A10D_CAPABILITIES = DspDeviceCapabilities(
    device_id="awave_a10d",
    crossover_modes=("full", "high_pass", "low_pass", "band_pass"),
    crossover_families=("butterworth", "bessel", "linkwitz_riley"),
    crossover_slopes_db_oct=(6, 12, 18, 24, 30, 36, 42, 48),
    crossover_frequency_min_hz=20.0,
    crossover_frequency_max_hz=20_000.0,
    crossover_frequency_steps=68,
    delay_max_ms=15.0,
)


@dataclass(frozen=True, slots=True)
class DspChannelConfig:
    channel_id: str
    preamp_db: float = 0.0
    delay_ms: float = 0.0
    polarity_inverted: bool = False
    eq_bands: tuple[DspEqBand, ...] = ()
    shelf_bands: tuple[DspShelfBand, ...] = ()
    all_pass_bands: tuple[DspAllPassBand, ...] = ()
    phase_rotation_deg: float = 0.0
    high_pass: DspCrossoverFilter | None = None
    low_pass: DspCrossoverFilter | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.channel_id, str) or not self.channel_id.strip():
            raise ValueError("DSP channel_id must be a non-empty string.")
        if not _finite_number(self.preamp_db) or not -60.0 <= self.preamp_db <= 12.0:
            raise ValueError("DSP preamp must be finite and in the range -60..12 dB.")
        if not _finite_number(self.delay_ms) or not 0.0 <= self.delay_ms <= 15.0:
            raise ValueError("Awave A10D delay must be finite and in the range 0..15 ms.")
        if not isinstance(self.polarity_inverted, bool):
            raise TypeError("DSP polarity_inverted must be a boolean.")
        if not isinstance(self.eq_bands, tuple) or not all(
            isinstance(band, DspEqBand) for band in self.eq_bands
        ):
            raise TypeError("DSP eq_bands must be a tuple of DspEqBand values.")
        if len(self.eq_bands) > 31:
            raise ValueError("A DSP channel cannot contain more than 31 EQ bands.")
        if not isinstance(self.shelf_bands, tuple) or not all(
            isinstance(band, DspShelfBand) for band in self.shelf_bands
        ):
            raise TypeError("DSP shelf_bands must be a tuple of DspShelfBand values.")
        if not isinstance(self.all_pass_bands, tuple) or not all(
            isinstance(band, DspAllPassBand) for band in self.all_pass_bands
        ):
            raise TypeError("DSP all_pass_bands must be a tuple of DspAllPassBand values.")
        if self.high_pass is not None and (not isinstance(self.high_pass, DspCrossoverFilter) or self.high_pass.filter_type != "high_pass"):
            raise TypeError("high_pass must be a high_pass DspCrossoverFilter or None.")
        if self.low_pass is not None and (not isinstance(self.low_pass, DspCrossoverFilter) or self.low_pass.filter_type != "low_pass"):
            raise TypeError("low_pass must be a low_pass DspCrossoverFilter or None.")
        if self.high_pass is not None and self.low_pass is not None and self.high_pass.frequency_hz >= self.low_pass.frequency_hz:
            raise ValueError("Band-pass crossover requires HPF frequency below LPF frequency.")
        if not _finite_number(self.phase_rotation_deg):
            raise ValueError("DSP phase rotation must be a finite number.")
        if not 0.0 <= self.phase_rotation_deg <= 360.0 or not math.isclose(
            self.phase_rotation_deg / 6.0,
            round(self.phase_rotation_deg / 6.0),
            rel_tol=0.0,
            abs_tol=1e-8,
        ):
            raise ValueError("DSP phase rotation must be 0..360 degrees in 6-degree steps.")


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
        nyquist_hz = self.sample_rate_hz / 2.0
        for channel in self.channels:
            frequencies = (
                *(band.frequency_hz for band in channel.eq_bands),
                *(band.frequency_hz for band in channel.shelf_bands),
                *(band.frequency_hz for band in channel.all_pass_bands),
                *((channel.high_pass.frequency_hz,) if channel.high_pass is not None else ()),
                *((channel.low_pass.frequency_hz,) if channel.low_pass is not None else ()),
            )
            if any(frequency >= nyquist_hz for frequency in frequencies):
                raise ValueError(
                    f"DSP filter frequencies must be below Nyquist ({nyquist_hz:g} Hz)."
                )
        channel_ids = [channel.channel_id for channel in self.channels]
        if len(channel_ids) != len(set(channel_ids)):
            raise ValueError("DSP profile channel IDs must be unique.")
