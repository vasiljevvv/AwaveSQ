"""Build a vendor-neutral DSP profile from an AutoEQ result."""
from __future__ import annotations

from awavesq.core.autoeq import AutoEqResult
from awavesq.domain.dsp import DspChannelConfig, DspEqBand, DspProfile


class BuildDspProfile:
    """Convert AutoEQ filters to an interchange profile, not a vendor file."""

    def execute(
        self,
        *,
        profile_name: str,
        channel_id: str,
        sample_rate_hz: int,
        autoeq: AutoEqResult,
        delay_ms: float = 0.0,
        polarity_inverted: bool = False,
    ) -> DspProfile:
        bands = tuple(
            DspEqBand(
                frequency_hz=item.frequency_hz,
                gain_db=item.gain_db,
                q=item.q,
            )
            for item in autoeq.filters
        )
        channel = DspChannelConfig(
            channel_id=channel_id,
            preamp_db=autoeq.recommended_preamp_db,
            delay_ms=delay_ms,
            polarity_inverted=polarity_inverted,
            eq_bands=bands,
        )
        return DspProfile(
            name=profile_name,
            sample_rate_hz=sample_rate_hz,
            channels=(channel,),
        )
