from __future__ import annotations

import pytest

from awavesq.application.target_curve_file import parse_target_curve_txt


def test_parse_target_curve_txt_accepts_comments_header_and_common_delimiters():
    frequencies, levels = parse_target_curve_txt(
        "\\ufeffFrequency_Hz;Level_dB\\n"
        "# target exported from REW\\n"
        "20;4.5\\n"
        "40 2.0\\n"
        "80,0\\n"
        "160: -1.5\\n"
    )
    assert frequencies == (20.0, 40.0, 80.0, 160.0)
    assert levels == (4.5, 2.0, 0.0, -1.5)


def test_parse_target_curve_txt_rejects_unsorted_and_duplicate_frequencies():
    with pytest.raises(ValueError, match="строго возрастать"):
        parse_target_curve_txt("20 0\\n100 1\\n80 2")
    with pytest.raises(ValueError, match="строго возрастать"):
        parse_target_curve_txt("20 0\\n20 1")


@pytest.mark.parametrize(
    "content",
    [
        "20 0",
        "0 0\\n100 1",
        "20 nan\\n100 1",
        "20 0\\n100 101",
        "20 0 1\\n100 1",
        "frequency level\\n20 0\\ninvalid 1",
    ],
)
def test_parse_target_curve_txt_rejects_invalid_data(content):
    with pytest.raises(ValueError):
        parse_target_curve_txt(content)
