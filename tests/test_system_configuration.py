from __future__ import annotations

import uuid

import pytest

from awavesq.domain.system_configuration import (
    AcousticCrossover, CrossoverAlignment, CrossoverKind, SpeakerPosition,
    SpeakerSide, SpeakerType, SystemConfiguration, VehicleSpeaker,
)


def speaker(name, position, side, kind, channels):
    return VehicleSpeaker(str(uuid.uuid4()), name, position, side, kind, channels)


def test_system_configuration_tracks_used_and_free_channels():
    config = SystemConfiguration(8, (
        speaker("Left fullrange", SpeakerPosition.FRONT_PILLAR, SpeakerSide.LEFT, SpeakerType.FULLRANGE, (1,)),
        speaker("Right fullrange", SpeakerPosition.FRONT_PILLAR, SpeakerSide.RIGHT, SpeakerType.FULLRANGE, (2,)),
        speaker("Subwoofer", SpeakerPosition.TRUNK, SpeakerSide.CENTER, SpeakerType.SUBWOOFER, (7, 8)),
    ), str(uuid.uuid4()))
    assert config.used_dsp_channels == (1, 2, 7, 8)
    assert config.free_dsp_channels == (3, 4, 5, 6)
    assert config.unused_channel_count == 4


def test_non_subwoofer_must_use_exactly_one_channel():
    with pytest.raises(ValueError, match="non-subwoofer"):
        speaker("Left midbass", SpeakerPosition.FRONT_DOOR, SpeakerSide.LEFT, SpeakerType.MIDBASS, (1, 2))


@pytest.mark.parametrize("channels", [(1,), (1, 2)])
def test_subwoofer_may_use_one_or_two_channels(channels):
    item = speaker("Subwoofer", SpeakerPosition.TRUNK, SpeakerSide.CENTER, SpeakerType.SUBWOOFER, channels)
    assert item.dsp_channel_ids == channels


def test_subwoofer_cannot_use_three_channels():
    with pytest.raises(ValueError, match="one or two"):
        speaker("Subwoofer", SpeakerPosition.TRUNK, SpeakerSide.CENTER, SpeakerType.SUBWOOFER, (1, 2, 3))


def test_channel_cannot_be_shared_between_independent_speakers():
    left = speaker("Left midbass", SpeakerPosition.FRONT_DOOR, SpeakerSide.LEFT, SpeakerType.MIDBASS, (1,))
    right = speaker("Right midbass", SpeakerPosition.FRONT_DOOR, SpeakerSide.RIGHT, SpeakerType.MIDBASS, (1,))
    with pytest.raises(ValueError, match="assigned to both"):
        SystemConfiguration(4, (left, right), str(uuid.uuid4()))


def test_disabled_speaker_does_not_reserve_channel():
    disabled = VehicleSpeaker(str(uuid.uuid4()), "Unused", SpeakerPosition.FRONT_DOOR, SpeakerSide.LEFT,
                              SpeakerType.MIDBASS, (1,), enabled=False)
    active = speaker("Active", SpeakerPosition.FRONT_DOOR, SpeakerSide.RIGHT, SpeakerType.MIDBASS, (1,))
    config = SystemConfiguration(2, (disabled, active), str(uuid.uuid4()))
    assert config.used_dsp_channels == (1,)


def test_speaker_type_is_constrained_by_position():
    with pytest.raises(ValueError, match="not valid"):
        speaker("Door tweeter", SpeakerPosition.FRONT_DOOR, SpeakerSide.LEFT, SpeakerType.TWEETER, (1,))


def test_acoustic_hpf_and_lpf_can_be_independently_disabled():
    item = VehicleSpeaker(
        str(uuid.uuid4()), "Left midbass", SpeakerPosition.FRONT_DOOR, SpeakerSide.LEFT,
        SpeakerType.MIDBASS, (1,),
        acoustic_hpf=AcousticCrossover(CrossoverKind.HIGH_PASS, 70.0, CrossoverAlignment.LINKWITZ_RILEY, 24),
        acoustic_lpf=None,
    )
    assert item.acoustic_hpf is not None
    assert item.acoustic_lpf is None


def test_acoustic_crossover_rejects_wrong_filter_kind():
    with pytest.raises(ValueError, match="high-pass"):
        VehicleSpeaker(
            str(uuid.uuid4()), "Left midbass", SpeakerPosition.FRONT_DOOR, SpeakerSide.LEFT,
            SpeakerType.MIDBASS, (1,),
            acoustic_hpf=AcousticCrossover(CrossoverKind.LOW_PASS, 70.0, CrossoverAlignment.BUTTERWORTH, 24),
        )


def test_acoustic_hpf_must_be_below_lpf():
    with pytest.raises(ValueError, match="below"):
        VehicleSpeaker(
            str(uuid.uuid4()), "Left midbass", SpeakerPosition.FRONT_DOOR, SpeakerSide.LEFT,
            SpeakerType.MIDBASS, (1,),
            acoustic_hpf=AcousticCrossover(CrossoverKind.HIGH_PASS, 400.0, CrossoverAlignment.LINKWITZ_RILEY, 24),
            acoustic_lpf=AcousticCrossover(CrossoverKind.LOW_PASS, 70.0, CrossoverAlignment.LINKWITZ_RILEY, 24),
        )


def test_linkwitz_riley_rejects_odd_slope():
    with pytest.raises(ValueError, match="Linkwitz-Riley"):
        AcousticCrossover(CrossoverKind.HIGH_PASS, 100.0, CrossoverAlignment.LINKWITZ_RILEY, 18)


def test_configuration_rejects_channel_outside_dsp_capacity():
    item = speaker("Subwoofer", SpeakerPosition.TRUNK, SpeakerSide.CENTER, SpeakerType.SUBWOOFER, (7, 8))
    with pytest.raises(ValueError, match="only 6 channels"):
        SystemConfiguration(6, (item,), str(uuid.uuid4()))



def test_two_enabled_speakers_cannot_occupy_same_vehicle_slot():
    left_a = speaker("Left midbass A", SpeakerPosition.FRONT_DOOR, SpeakerSide.LEFT,
                     SpeakerType.MIDBASS, (1,))
    left_b = speaker("Left coaxial B", SpeakerPosition.FRONT_DOOR, SpeakerSide.LEFT,
                     SpeakerType.COAXIAL, (2,))
    with pytest.raises(ValueError, match="Only one enabled speaker"):
        SystemConfiguration(4, (left_a, left_b), str(uuid.uuid4()))


def test_cabin_speaker_cannot_use_center_side():
    with pytest.raises(ValueError, match="LEFT or RIGHT"):
        speaker("Center door speaker", SpeakerPosition.FRONT_DOOR, SpeakerSide.CENTER,
                SpeakerType.MIDBASS, (1,))
