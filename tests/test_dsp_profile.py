import pytest

from awavesq.domain.dsp import (
    AWAVE_A10D_CAPABILITIES,
    DspAllPassBand,
    DspCrossoverFilter,
    DspChannelConfig,
    DspDeviceCapabilities,
    DspEqBand,
    DspProfile,
    DspShelfBand,
)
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
                shelf_bands=(
                    DspShelfBand("low_shelf", 120.0, 2.0, 0.8),
                    DspShelfBand("high_shelf", 12_000.0, 1.5, 1.0),
                ),
                all_pass_bands=(DspAllPassBand(700.0, 0.8),),
                phase_rotation_deg=6.0,
                high_pass=DspCrossoverFilter("high_pass", 400.0, "linkwitz_riley", 24),
                low_pass=DspCrossoverFilter("low_pass", 18_000.0, "butterworth", 12),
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


def test_dsp_profile_rejects_boolean_schema_version() -> None:
    with pytest.raises(TypeError, match="schema version"):
        DspProfile("invalid", 48_000, (DspChannelConfig("left"),), schema_version=True)


def test_dsp_channel_rejects_invalid_runtime_types() -> None:
    with pytest.raises(TypeError, match="polarity"):
        DspChannelConfig("left", polarity_inverted=1)
    with pytest.raises(TypeError, match="tuple"):
        DspChannelConfig("left", eq_bands=[DspEqBand(100.0, 0.0, 1.0)])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("polarity_inverted", "false"),
        ("channel_id", 12),
        ("preamp_db", "0"),
    ],
)
def test_dsp_profile_reader_rejects_coerced_channel_values(field: str, value: object) -> None:
    payload = profile_to_dict(_profile())
    payload["channels"][0][field] = value
    with pytest.raises(ValueError, match="Invalid DSP profile"):
        profile_from_dict(payload)


def test_dsp_profile_reader_rejects_boolean_sample_rate() -> None:
    payload = profile_to_dict(_profile())
    payload["sample_rate_hz"] = True
    with pytest.raises(ValueError, match="sample_rate_hz"):
        profile_from_dict(payload)


def test_dsp_profile_reader_rejects_invalid_json(tmp_path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{invalid", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot read"):
        read_dsp_profile(path)


def test_dsp_profile_rejects_more_than_31_eq_bands() -> None:
    bands = tuple(DspEqBand(100.0 + index * 100, 0.0, 1.0) for index in range(32))
    with pytest.raises(ValueError, match="31 EQ bands"):
        DspChannelConfig("left", eq_bands=bands)


def test_dsp_profile_rejects_invalid_shelf_and_all_pass_types() -> None:
    with pytest.raises(ValueError, match="low_shelf or high_shelf"):
        DspShelfBand("peaking", 1_000.0, 3.0)
    with pytest.raises(TypeError, match="shelf_bands"):
        DspChannelConfig("left", shelf_bands=[DspShelfBand("low_shelf", 100.0, 2.0)])
    with pytest.raises(ValueError, match="all-pass"):
        DspAllPassBand(1_000.0, 0.0)


def test_dsp_profile_reader_accepts_legacy_channels_without_new_filter_arrays() -> None:
    payload = profile_to_dict(_profile())
    for channel in payload["channels"]:
        channel.pop("shelf_bands")
        channel.pop("all_pass_bands")
    profile = profile_from_dict(payload)
    assert all(not channel.shelf_bands for channel in profile.channels)
    assert all(not channel.all_pass_bands for channel in profile.channels)


def test_dsp_profile_reader_rejects_non_numeric_shelf_values() -> None:
    payload = profile_to_dict(_profile())
    payload["channels"][0]["shelf_bands"][0]["slope"] = True
    with pytest.raises(ValueError, match="Invalid DSP profile"):
        profile_from_dict(payload)


def test_dsp_profile_reader_rejects_invalid_all_pass_q() -> None:
    payload = profile_to_dict(_profile())
    payload["channels"][0]["all_pass_bands"][0]["q"] = 0.0
    with pytest.raises(ValueError, match="Invalid DSP profile"):
        profile_from_dict(payload)


@pytest.mark.parametrize("rotation", [6.00005, -6.0, 366.0, True])
def test_dsp_channel_rejects_phase_rotation_outside_six_degree_grid(rotation) -> None:
    with pytest.raises((TypeError, ValueError), match="phase rotation"):
        DspChannelConfig("left", phase_rotation_deg=rotation)


def test_dsp_profile_reader_rejects_off_grid_phase_rotation() -> None:
    payload = profile_to_dict(_profile())
    payload["channels"][0]["phase_rotation_deg"] = 6.00005
    with pytest.raises(ValueError, match="Invalid DSP profile"):
        profile_from_dict(payload)


@pytest.mark.parametrize(
    "channel",
    [
        DspChannelConfig("left", eq_bands=(DspEqBand(24_000.0, -2.0, 1.0),)),
        DspChannelConfig("left", shelf_bands=(DspShelfBand("high_shelf", 24_001.0, 1.0),)),
        DspChannelConfig("left", all_pass_bands=(DspAllPassBand(25_000.0, 0.8),)),
    ],
)
def test_dsp_profile_rejects_filter_frequencies_at_or_above_nyquist(channel) -> None:
    with pytest.raises(ValueError, match="below Nyquist"):
        DspProfile("invalid", 48_000, (channel,))



def test_awave_a10d_delay_accepts_exact_15_ms_limit() -> None:
    channel = DspChannelConfig("left", delay_ms=15.0)
    assert channel.delay_ms == 15.0


def test_vendor_neutral_dsp_channel_allows_delay_above_a10d_limit() -> None:
    channel = DspChannelConfig("future-dsp", delay_ms=100.0)
    assert channel.delay_ms == 100.0


def test_vendor_neutral_dsp_channel_rejects_negative_delay() -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        DspChannelConfig("invalid", delay_ms=-0.001)


@pytest.mark.parametrize("delay_ms", [15.000001, 100.0])
def test_awave_a10d_capabilities_reject_delay_above_hardware_limit(delay_ms: float) -> None:
    channel = DspChannelConfig("left", delay_ms=delay_ms)
    with pytest.raises(ValueError, match="must not exceed 15 ms"):
        AWAVE_A10D_CAPABILITIES.validate_channel(channel)



def test_awave_a10d_crossover_capabilities_match_dsp6_8() -> None:
    capabilities = AWAVE_A10D_CAPABILITIES
    assert capabilities.crossover_modes == ("full", "high_pass", "low_pass", "band_pass")
    assert capabilities.crossover_families == ("butterworth", "bessel", "linkwitz_riley")
    assert capabilities.crossover_slopes_db_oct == (6, 12, 18, 24, 30, 36, 42, 48)
    assert capabilities.crossover_frequency_min_hz == 20.0
    assert capabilities.crossover_frequency_max_hz == 20_000.0
    assert capabilities.crossover_frequency_steps == 68
    assert capabilities.delay_max_ms == 15.0


@pytest.mark.parametrize("slope", [6, 12, 18, 24, 30, 36, 42, 48])
@pytest.mark.parametrize("family", ["butterworth", "bessel"])
def test_awave_a10d_accepts_documented_crossover_families_and_slopes(
    family: str, slope: int
) -> None:
    crossover = DspCrossoverFilter("high_pass", 400.0, family, slope)
    AWAVE_A10D_CAPABILITIES.validate_filter(crossover)


@pytest.mark.parametrize("family", ["butterworth", "bessel", "linkwitz_riley"])
@pytest.mark.parametrize("slope", [12, 24, 36, 48])
def test_awave_a10d_accepts_even_order_linkwitz_riley(
    family: str, slope: int
) -> None:
    crossover = DspCrossoverFilter("low_pass", 4_000.0, family, slope)
    AWAVE_A10D_CAPABILITIES.validate_filter(crossover)


@pytest.mark.parametrize(
    "crossover",
    [
        DspCrossoverFilter("high_pass", 19.9),
        DspCrossoverFilter("low_pass", 20_000.1),
    ],
)
def test_awave_a10d_rejects_crossover_frequency_outside_hardware_range(crossover) -> None:
    with pytest.raises(ValueError, match="20..20000 Hz"):
        AWAVE_A10D_CAPABILITIES.validate_filter(crossover)


def test_dsp_profile_checks_crossover_frequencies_against_nyquist() -> None:
    channel = DspChannelConfig(
        "left", high_pass=DspCrossoverFilter("high_pass", 24_000.0)
    )
    with pytest.raises(ValueError, match="below Nyquist"):
        DspProfile("invalid", 48_000, (channel,))



def test_awave_a10d_validates_full_channel_crossover_configuration() -> None:
    channel = DspChannelConfig(
        "midbass",
        delay_ms=15.0,
        high_pass=DspCrossoverFilter("high_pass", 70.0, "linkwitz_riley", 24),
        low_pass=DspCrossoverFilter("low_pass", 400.0, "linkwitz_riley", 24),
    )
    AWAVE_A10D_CAPABILITIES.validate_channel(channel)


def test_awave_a10d_device_validation_rejects_out_of_range_crossover() -> None:
    channel = DspChannelConfig(
        "sub",
        low_pass=DspCrossoverFilter("low_pass", 20_001.0),
    )
    with pytest.raises(ValueError, match="20..20000 Hz"):
        AWAVE_A10D_CAPABILITIES.validate_channel(channel)


def test_awave_a10d_device_validation_rejects_excess_delay() -> None:
    # Generic model can represent wider future devices; the A10D adapter cannot.
    channel = DspChannelConfig("left", delay_ms=15.0)
    from dataclasses import replace

    with pytest.raises(ValueError, match="must not exceed 14 ms"):
        replace(AWAVE_A10D_CAPABILITIES, delay_max_ms=14.0).validate_channel(channel)

    
@pytest.mark.parametrize(
    ("modes", "channel", "expected_mode"),
    [
        (
            ("full",),
            DspChannelConfig(
                "high-pass-only",
                high_pass=DspCrossoverFilter("high_pass", 80.0),
            ),
            "high_pass",
        ),
        (
            ("high_pass", "low_pass"),
            DspChannelConfig(
                "band-pass",
                high_pass=DspCrossoverFilter("high_pass", 80.0),
                low_pass=DspCrossoverFilter("low_pass", 400.0),
            ),
            "band_pass",
        ),
    ],
)
def test_device_capabilities_reject_unsupported_channel_crossover_modes(
    modes, channel, expected_mode
) -> None:
    capabilities = DspDeviceCapabilities(
        device_id="test_dsp",
        crossover_modes=modes,
        crossover_families=("butterworth",),
        crossover_slopes_db_oct=(24,),
        crossover_frequency_min_hz=20.0,
        crossover_frequency_max_hz=20_000.0,
        crossover_frequency_steps=68,
        delay_max_ms=15.0,
    )
    with pytest.raises(ValueError, match=f"does not support {expected_mode} crossover mode"):
        capabilities.validate_channel(channel)
