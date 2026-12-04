"""Immutable vehicle speaker layout, DSP routing and acoustic crossover targets.

Acoustic crossover targets describe desired/measured transducer behaviour, not
electrical DSP filter settings.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math
import uuid


class SpeakerPosition(StrEnum):
    FRONT_PILLAR = "front_pillar"
    FRONT_DOOR = "front_door"
    REAR_DOOR = "rear_door"
    TRUNK = "trunk"


class SpeakerSide(StrEnum):
    LEFT = "left"
    RIGHT = "right"
    CENTER = "center"


class SpeakerType(StrEnum):
    FULLRANGE = "fullrange"
    TWEETER = "tweeter"
    MIDBASS = "midbass"
    COAXIAL = "coaxial"
    SUBWOOFER = "subwoofer"


class CrossoverKind(StrEnum):
    HIGH_PASS = "high_pass"
    LOW_PASS = "low_pass"


class CrossoverAlignment(StrEnum):
    BUTTERWORTH = "butterworth"
    BESSEL = "bessel"
    LINKWITZ_RILEY = "linkwitz_riley"


_ALLOWED_SLOPES = (6, 12, 18, 24, 30, 36, 42, 48)
_ALLOWED_TYPES = {
    SpeakerPosition.FRONT_PILLAR: {SpeakerType.FULLRANGE, SpeakerType.TWEETER},
    SpeakerPosition.FRONT_DOOR: {SpeakerType.MIDBASS, SpeakerType.COAXIAL},
    SpeakerPosition.REAR_DOOR: {SpeakerType.MIDBASS, SpeakerType.COAXIAL},
    SpeakerPosition.TRUNK: {SpeakerType.SUBWOOFER},
}


def _uuid(value: str, field_name: str) -> None:
    try:
        uuid.UUID(value)
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError(f"{field_name} must be a UUID.") from error


@dataclass(frozen=True, slots=True)
class AcousticCrossover:
    """One desired acoustic HPF or LPF; None means that boundary is disabled."""

    kind: CrossoverKind
    frequency_hz: float
    alignment: CrossoverAlignment
    slope_db_oct: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, CrossoverKind):
            raise TypeError("Acoustic crossover kind must be CrossoverKind.")
        if not isinstance(self.alignment, CrossoverAlignment):
            raise TypeError("Acoustic crossover alignment must be CrossoverAlignment.")
        if isinstance(self.frequency_hz, bool) or not isinstance(self.frequency_hz, (int, float)):
            raise TypeError("Acoustic crossover frequency must be numeric.")
        if not math.isfinite(self.frequency_hz) or not 10.0 <= self.frequency_hz <= 30_000.0:
            raise ValueError("Acoustic crossover frequency must be in the range 10..30000 Hz.")
        if isinstance(self.slope_db_oct, bool) or self.slope_db_oct not in _ALLOWED_SLOPES:
            raise ValueError("Acoustic crossover slope must be 6..48 dB/oct in 6 dB steps.")
        if self.alignment is CrossoverAlignment.LINKWITZ_RILEY and self.slope_db_oct not in (12, 24, 36, 48):
            raise ValueError("Linkwitz-Riley acoustic slopes must be 12, 24, 36 or 48 dB/oct.")


@dataclass(frozen=True, slots=True)
class VehicleSpeaker:
    """One physical transducer and its DSP channel routing."""

    speaker_id: str
    name: str
    position: SpeakerPosition
    side: SpeakerSide
    speaker_type: SpeakerType
    dsp_channel_ids: tuple[int, ...]
    acoustic_hpf: AcousticCrossover | None = None
    acoustic_lpf: AcousticCrossover | None = None
    enabled: bool = True

    def __post_init__(self) -> None:
        _uuid(self.speaker_id, "speaker_id")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Speaker name cannot be empty.")
        if not isinstance(self.position, SpeakerPosition) or not isinstance(self.side, SpeakerSide):
            raise TypeError("Speaker position and side must use their enum types.")
        if not isinstance(self.speaker_type, SpeakerType):
            raise TypeError("speaker_type must be SpeakerType.")
        if self.position is SpeakerPosition.TRUNK and self.side is not SpeakerSide.CENTER:
            raise ValueError("Trunk subwoofer position must use CENTER side.")
        if self.position is not SpeakerPosition.TRUNK and self.side is SpeakerSide.CENTER:
            raise ValueError("Cabin speakers must use LEFT or RIGHT side.")
        if self.speaker_type not in _ALLOWED_TYPES[self.position]:
            raise ValueError("Speaker type is not valid for this vehicle position.")
        if not isinstance(self.dsp_channel_ids, tuple) or not self.dsp_channel_ids:
            raise ValueError("A speaker must be assigned at least one DSP channel.")
        if len(set(self.dsp_channel_ids)) != len(self.dsp_channel_ids):
            raise ValueError("A speaker cannot assign the same DSP channel more than once.")
        if self.speaker_type is SpeakerType.SUBWOOFER:
            if len(self.dsp_channel_ids) not in (1, 2):
                raise ValueError("A subwoofer may use one or two DSP channels.")
        elif len(self.dsp_channel_ids) != 1:
            raise ValueError("Every non-subwoofer speaker must use exactly one DSP channel.")
        if any(isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in self.dsp_channel_ids):
            raise ValueError("DSP channel IDs must be positive integers.")
        if self.acoustic_hpf is not None:
            if not isinstance(self.acoustic_hpf, AcousticCrossover):
                raise TypeError("acoustic_hpf must be AcousticCrossover or None.")
            if self.acoustic_hpf.kind is not CrossoverKind.HIGH_PASS:
                raise ValueError("acoustic_hpf must contain a high-pass target.")
        if self.acoustic_lpf is not None:
            if not isinstance(self.acoustic_lpf, AcousticCrossover):
                raise TypeError("acoustic_lpf must be AcousticCrossover or None.")
            if self.acoustic_lpf.kind is not CrossoverKind.LOW_PASS:
                raise ValueError("acoustic_lpf must contain a low-pass target.")
        if self.acoustic_hpf and self.acoustic_lpf:
            if self.acoustic_hpf.frequency_hz >= self.acoustic_lpf.frequency_hz:
                raise ValueError("Acoustic HPF frequency must be below acoustic LPF frequency.")
        if not isinstance(self.enabled, bool):
            raise TypeError("Speaker enabled state must be boolean.")


@dataclass(frozen=True, slots=True)
class SystemConfiguration:
    """Complete speaker/channel topology and the system-wide target curve."""

    dsp_channel_count: int
    speakers: tuple[VehicleSpeaker, ...]
    target_curve_id: str

    def __post_init__(self) -> None:
        if isinstance(self.dsp_channel_count, bool) or not isinstance(self.dsp_channel_count, int):
            raise TypeError("DSP channel count must be an integer.")
        if not 1 <= self.dsp_channel_count <= 32:
            raise ValueError("DSP channel count must be in the range 1..32.")
        if not isinstance(self.speakers, tuple) or not all(isinstance(item, VehicleSpeaker) for item in self.speakers):
            raise TypeError("speakers must be a tuple of VehicleSpeaker.")
        _uuid(self.target_curve_id, "target_curve_id")
        speaker_ids = [item.speaker_id for item in self.speakers]
        if len(speaker_ids) != len(set(speaker_ids)):
            raise ValueError("Speaker IDs must be unique.")
        active_slots = [(item.position, item.side) for item in self.speakers if item.enabled]
        if len(active_slots) != len(set(active_slots)):
            raise ValueError("Only one enabled speaker may occupy each vehicle position and side.")
        occupied: dict[int, str] = {}
        for speaker in self.speakers:
            if not speaker.enabled:
                continue
            for channel_id in speaker.dsp_channel_ids:
                if channel_id > self.dsp_channel_count:
                    raise ValueError(
                        f"Speaker {speaker.name!r} uses DSP channel {channel_id}, "
                        f"but the configured DSP has only {self.dsp_channel_count} channels."
                    )
                previous = occupied.get(channel_id)
                if previous is not None:
                    raise ValueError(
                        f"DSP channel {channel_id} is assigned to both {previous!r} "
                        f"and {speaker.name!r}."
                    )
                occupied[channel_id] = speaker.name

    @property
    def used_dsp_channels(self) -> tuple[int, ...]:
        return tuple(sorted({
            channel
            for speaker in self.speakers if speaker.enabled
            for channel in speaker.dsp_channel_ids
        }))

    @property
    def free_dsp_channels(self) -> tuple[int, ...]:
        used = set(self.used_dsp_channels)
        return tuple(channel for channel in range(1, self.dsp_channel_count + 1) if channel not in used)

    @property
    def unused_channel_count(self) -> int:
        return len(self.free_dsp_channels)
