import pytest

from awavesq.domain.measurement import (
    mmm_averaging_preset,
    mmm_capture_duration_seconds,
)


@pytest.mark.parametrize(
    ("speaker_class", "minimum", "recommended", "maximum"),
    [
        ("wideband", 90, 100, 100),
        ("midrange", 70, 80, 80),
        ("midbass", 70, 80, 80),
        ("subwoofer", 40, 50, 50),
    ],
)
def test_mmm_averaging_presets(speaker_class, minimum, recommended, maximum):
    preset = mmm_averaging_preset(speaker_class)
    assert (preset.minimum_segments, preset.recommended_segments, preset.maximum_segments) == (
        minimum, recommended, maximum
    )


def test_mmm_averaging_preset_rejects_unknown_driver_class():
    with pytest.raises(ValueError, match="speaker_class"):
        mmm_averaging_preset("tweeter-ish")


def test_mmm_capture_duration_uses_exact_first_window_plus_hops():
    duration = mmm_capture_duration_seconds(48_000, 65_536, 4_096, 100)
    assert duration == pytest.approx((65_536 + 99 * 4_096) / 48_000)
    assert duration == pytest.approx(9.8133333333)


def test_mmm_capture_duration_rejects_invalid_timing():
    with pytest.raises(ValueError):
        mmm_capture_duration_seconds(48_000, 65_536, 65_537, 10)
    with pytest.raises(TypeError):
        mmm_capture_duration_seconds(48_000, 65_536, 4_096, True)
