"""Locale-independent text formatting for PEQ-only DSP copy/paste exports."""

from __future__ import annotations

from awavesq.application.use_cases.dsp_eq_copy_paste import DspEqCopyPasteExport


def _number(value: float) -> str:
    """Format a float deterministically with a decimal point and no locale effects."""
    return format(value, ".17g")


def format_dsp_eq_copy_paste(export: DspEqCopyPasteExport) -> str:
    """Return a tab-separated PEQ block; this is not a vendor-native DSP file."""
    if not isinstance(export, DspEqCopyPasteExport):
        raise TypeError("export must be a DspEqCopyPasteExport.")
    if not export.filters:
        return ""
    rows = ["Type\tFrequency (Hz)\tGain (dB)\tQ"]
    rows.extend(
        "\t".join(
            ("PEQ", _number(item.frequency_hz), _number(item.gain_db), _number(item.q))
        )
        for item in export.filters
    )
    return "\n".join(rows)


def format_dsp_eq_headroom_advisory(export: DspEqCopyPasteExport) -> str:
    """Keep the AutoEQ preamp recommendation outside the PEQ clipboard payload."""
    if not isinstance(export, DspEqCopyPasteExport):
        raise TypeError("export must be a DspEqCopyPasteExport.")
    return (
        f"Channel {export.channel_id}: AutoEQ recommends a preamp/headroom adjustment "
        f"of {_number(export.recommended_preamp_db)} dB. Apply or verify this separately "
        "in the DSP; it is not included in the PEQ copy block."
    )


def format_dsp_manual_setup_checklist(export: DspEqCopyPasteExport) -> str:
    """List DSP settings intentionally left for the user to enter manually."""
    if not isinstance(export, DspEqCopyPasteExport):
        raise TypeError("export must be a DspEqCopyPasteExport.")
    return "\\n".join(
        (
            f"Manual DSP setup — channel {export.channel_id}",
            "[ ] Set the required HPF/LPF crossover frequencies, alignments and slopes.",
            "[ ] Set the channel output gain / level.",
            "[ ] Set phase and polarity.",
            "[ ] Set channel delay / time alignment.",
            "[ ] Apply or verify the separate AutoEQ preamp/headroom recommendation.",
        )
    )
