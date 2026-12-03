import json

import pytest

from awavesq.domain.dsp import DspChannelConfig, DspEqBand, DspProfile
from awavesq.infrastructure.dsp_json import (
    profile_from_dict,
    profile_to_dict,
    read_dsp_profile,
    write_dsp_profile,
)


def _profile() -> DspProfile:
    return DspProfile(
        name="Front stage",
        sample_rate_hz=48_000,
        channels=(
            DspChannelConfig(
                channel_id="front_left",
                preamp_db=-3.0,
                delay_ms=4.2,
                eq_bands=(DspEqBand(1_000.0, -2.5, 1.2),),
            ),
            DspChannelConfig(channel_id="front_right"),
        ),
    )


def test_dsp_profile_json_round_trip(tmp_path) -> None:
    expected = _profile()
    path = write_dsp_profile(expected, tmp_path / "nested" / "profile.json")
    actual = read_dsp_profile(path)
    assert actual == expected


def test_dsp_profile_dict_round_trip() -> None:
    expected = _profile()
    assert profile_from_dict(profile_to_dict(expected)) == expected


def test_dsp_profile_rejects_duplicate_channel_ids() -> None:
    channel = DspChannelConfig(channel_id="same")
    with pytest.raises(ValueError, match="unique"):
        DspProfile("invalid", 48_000, (channel, channel))


def test_dsp_profile_rejects_unsupported_schema_version() -> None:
    with pytest.raises(ValueError, match="schema version"):
        DspProfile("invalid", 48_000, (DspChannelConfig("left"),), schema_version=2)


def test_dsp_profile_reader_rejects_invalid_json(tmp_path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{invalid", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot read"):
        read_dsp_profile(path)


def test_dsp_profile_rejects_more_than_31_eq_bands() -> None:
    bands = tuple(DspEqBand(100.0 + index * 100, 0.0, 1.0) for index in range(32))
    with pytest.raises(ValueError, match="31 EQ bands"):
        DspChannelConfig("left", eq_bands=bands)
