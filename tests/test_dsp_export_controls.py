import numpy as np
import pytest

from awavesq.application.use_cases.dsp_export import BuildDspProfile
from awavesq.core.autoeq import AutoEqResult
from awavesq.domain.dsp import DspAllPassBand, DspShelfBand


def _empty_autoeq_result() -> AutoEqResult:
    values = np.array([0.0, 0.0, 0.0])
    return AutoEqResult(
        frequencies_hz=np.array([100.0, 1_000.0, 10_000.0]),
        measured_smoothed_db=values,
        target_db=values,
        corrected_db=values,
        residual_db=values,
        filters=(),
        initial_rms_error_db=0.0,
        final_rms_error_db=0.0,
        peak_boost_db=0.0,
        recommended_preamp_db=0.0,
        converged=True,
        optimizer_evaluations=1,
    )


def test_build_dsp_profile_preserves_manual_shelf_allpass_and_rotation() -> None:
    shelves = (DspShelfBand("high_shelf", 12_000.0, 1.5, 0.8),)
    all_pass = (DspAllPassBand(700.0, 0.9),)
    profile = BuildDspProfile().execute(
        profile_name="Front stage",
        channel_id="front_left",
        sample_rate_hz=48_000,
        autoeq=_empty_autoeq_result(),
        delay_ms=2.5,
        polarity_inverted=True,
        shelf_bands=shelves,
        all_pass_bands=all_pass,
        phase_rotation_deg=36.0,
    )
    channel = profile.channels[0]
    assert channel.shelf_bands == shelves
    assert channel.all_pass_bands == all_pass
    assert channel.phase_rotation_deg == 36.0
    assert channel.delay_ms == 2.5
    assert channel.polarity_inverted is True


def test_build_dsp_profile_validates_phase_rotation() -> None:
    with pytest.raises(ValueError, match="phase rotation"):
        BuildDspProfile().execute(
            profile_name="Invalid",
            channel_id="left",
            sample_rate_hz=48_000,
            autoeq=_empty_autoeq_result(),
            phase_rotation_deg=7.0,
        )
