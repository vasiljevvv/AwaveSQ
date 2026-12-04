import numpy as np
import pytest

from awavesq.application.use_cases.dsp_eq_copy_paste import (
    BuildDspEqCopyPasteExport,
    DspEqCopyPasteExport,
)
from awavesq.core.autoeq import AutoEqFilter, AutoEqResult
from awavesq.core.filters import Biquad
from awavesq.domain.dsp import DspEqBand
from awavesq.infrastructure.dsp_eq_copy_paste import (
    format_dsp_eq_copy_paste,
    format_dsp_eq_headroom_advisory,\n    format_dsp_manual_setup_checklist,
)


def _result(
    filters: tuple[AutoEqFilter, ...] = (),
    *,
    preamp: float = -3.25,
) -> AutoEqResult:
    values = np.array([0.0, 0.0, 0.0])
    return AutoEqResult(
        frequencies_hz=np.array([100.0, 1_000.0, 10_000.0]),
        measured_smoothed_db=values,
        target_db=values,
        corrected_db=values,
        residual_db=values,
        filters=filters,
        initial_rms_error_db=1.0,
        final_rms_error_db=0.5,
        peak_boost_db=2.0,
        recommended_preamp_db=preamp,
        converged=True,
        optimizer_evaluations=1,
    )


def _filter(frequency: float, gain: float, q: float) -> AutoEqFilter:
    return AutoEqFilter(frequency, gain, q, Biquad(1.0, 0.0, 0.0, 0.0, 0.0))


def test_copy_paste_export_contains_only_channel_peq_filters() -> None:
    result = _result((_filter(125.5, -2.25, 1.1), _filter(2_500.0, 1.75, 2.2)))
    export = BuildDspEqCopyPasteExport().execute(
        channel_id="front_left", autoeq=result
    )
    assert export.channel_id == "front_left"
    assert export.filters == (
        DspEqBand(125.5, -2.25, 1.1),
        DspEqBand(2_500.0, 1.75, 2.2),
    )
    assert export.recommended_preamp_db == -3.25


def test_copy_paste_formatter_is_tabular_and_locale_independent() -> None:
    export = BuildDspEqCopyPasteExport().execute(
        channel_id="front_left",
        autoeq=_result((_filter(125.5, -2.25, 1.1),)),
    )
    assert format_dsp_eq_copy_paste(export) == (
        "Type\tFrequency (Hz)\tGain (dB)\tQ\n"
        "PEQ\t125.5\t-2.25\t1.1"
    )


def test_headroom_advisory_is_separate_from_peq_payload() -> None:
    export = BuildDspEqCopyPasteExport().execute(
        channel_id="subwoofer", autoeq=_result()
    )
    assert format_dsp_eq_copy_paste(export) == ""
    advisory = format_dsp_eq_headroom_advisory(export)
    assert "-3.25 dB" in advisory
    assert "not included" in advisory


def test_copy_paste_export_blocks_filter_count_over_device_limit() -> None:
    filters = tuple(_filter(100.0 + index * 100.0, -1.0, 1.0) for index in range(3))
    with pytest.raises(ValueError, match="exceeding the selected DSP limit"):
        BuildDspEqCopyPasteExport().execute(
            channel_id="left",
            autoeq=_result(filters),
            maximum_filter_count=2,
        )


@pytest.mark.parametrize(
    ("filter_value", "message"),
    [
        (_filter(10.0, 0.0, 1.0), "frequency"),
        (_filter(1_000.0, 25.0, 1.0), "gain"),
        (_filter(1_000.0, 0.0, 51.0), "Q"),
    ],
)
def test_copy_paste_export_rejects_filter_values_outside_device_limits(
    filter_value: AutoEqFilter, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        BuildDspEqCopyPasteExport().execute(
            channel_id="left", autoeq=_result((filter_value,))
        )


def test_copy_paste_export_rejects_filter_at_or_above_nyquist() -> None:
    with pytest.raises(ValueError, match="outside Nyquist"):
        BuildDspEqCopyPasteExport().execute(
            channel_id="left",
            autoeq=_result(),
            sample_rate_hz=8_000,
            maximum_frequency_hz=4_000.0,
        )


def test_copy_paste_export_rejects_invalid_channel_and_non_autoeq_result() -> None:
    with pytest.raises(ValueError, match="channel_id"):
        BuildDspEqCopyPasteExport().execute(
            channel_id=" ", autoeq=_result()
        )
    with pytest.raises(TypeError, match="AutoEqResult"):
        BuildDspEqCopyPasteExport().execute(
            channel_id="left", autoeq=object()  # type: ignore[arg-type]
        )


def test_export_payload_cannot_be_constructed_with_too_many_filters() -> None:
    filters = tuple(DspEqBand(100.0 + index, 0.0, 1.0) for index in range(2))
    with pytest.raises(ValueError, match="no filters were omitted"):
        DspEqCopyPasteExport("left", filters, 0.0, 1)


def test_copy_paste_export_rejects_malformed_autoeq_filter_collection() -> None:
    malformed = _result()
    object.__setattr__(malformed, "filters", [object()])
    with pytest.raises(TypeError, match="tuple of AutoEqFilter"):
        BuildDspEqCopyPasteExport().execute(
            channel_id="left", autoeq=malformed
        )


def test_manual_setup_checklist_covers_settings_excluded_from_peq_block() -> None:
    export = BuildDspEqCopyPasteExport().execute(
        channel_id="front_left", autoeq=_result()
    )
    clipboard = format_dsp_eq_copy_paste(export)
    checklist = format_dsp_manual_setup_checklist(export)
    assert "crossover" not in clipboard.lower()
    assert "delay" not in clipboard.lower()
    assert "gain" not in clipboard.lower()
    assert "phase" not in clipboard.lower()
    assert "crossover frequencies" in checklist
    assert "output gain" in checklist
    assert "phase and polarity" in checklist
    assert "delay / time alignment" in checklist


def test_copy_paste_formatter_round_trips_full_float_precision() -> None:
    frequency = 1_234.5678901234567
    gain = -2.123456789012345
    quality = 1.2345678901234567
    export = BuildDspEqCopyPasteExport().execute(
        channel_id="front_left",
        autoeq=_result((_filter(frequency, gain, quality),)),
    )
    fields = format_dsp_eq_copy_paste(export).splitlines()[1].split("\\t")
    assert float(fields[1]) == frequency
    assert float(fields[2]) == gain
    assert float(fields[3]) == quality
