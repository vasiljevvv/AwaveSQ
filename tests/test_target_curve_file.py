from __future__ import annotations

import pytest

from awavesq.application.target_curve_file import parse_target_curve_txt


def test_parse_target_curve_txt_accepts_comments_header_and_common_delimiters():
    frequencies, levels = parse_target_curve_txt(
        "\ufeffFrequency_Hz;Level_dB\n"
        "# target exported from REW\n"
        "20;4.5\n"
        "40 2.0\n"
        "80,0\n"
        "160: -1.5\n"
    )
    assert frequencies == (20.0, 40.0, 80.0, 160.0)
    assert levels == (4.5, 2.0, 0.0, -1.5)


def test_parse_rew_export_with_metadata_and_freq_spl_header():
    # Representative prefix from REW 5.40 BB_curve.txt export.
    frequencies, levels = parse_target_curve_txt(
        "* Measurement data measured by REW V5.40 beta 134\\r\\n"
        "* Source: d:\\\\Target Curve\\\\BB_curve.txt\\r\\n"
        "* Format: Comma/Tab/Space delimited data\\r\\n"
        "* Target level: -40.0 dB\\r\\n"
        "* Measurement: BB_curve\\r\\n"
        "* Smoothing: 1/48 octave\\r\\n"
        "* Freq(Hz) SPL(dB)\\r\\n"
        "*\\r\\n"
        "20.000000 85.920\\r\\n"
        "20.144928 85.905\\r\\n"
        "20.290907 85.883\\r\\n"
        "20.437943 85.857\\r\\n"
    )
    assert frequencies == (20.0, 20.144928, 20.290907, 20.437943)
    assert levels == (85.920, 85.905, 85.883, 85.857)


def test_parse_target_curve_txt_rejects_unsorted_and_duplicate_frequencies():
    with pytest.raises(ValueError, match="строго возрастать"):
        parse_target_curve_txt("20 0\n100 1\n80 2")
    with pytest.raises(ValueError, match="строго возрастать"):
        parse_target_curve_txt("20 0\n20 1")


@pytest.mark.parametrize(
    "content",
    [
        "20 0",
        "0 0\n100 1",
        "20 nan\n100 1",
        "20 0\n100 101",
        "20 0 1\n100 1",
        "frequency level\n20 0\ninvalid 1",
    ],
)
def test_parse_target_curve_txt_rejects_invalid_data(content):
    with pytest.raises(ValueError):
        parse_target_curve_txt(content)
