import numpy as np
import pytest

from awavesq.application.use_cases.reference_alignment import AnalyzeReferenceAlignment
from awavesq.core.sweep import SweepAnalysis, TimingMarkers


def _analysis(
    delay_ms: float,
    phase_deg: float = 0.0,
    *,
    session: str = "run-1",
    points: int = 4_000,
    quadratic_rad_per_hz2: float = 0.0,
) -> SweepAnalysis:
    frequencies = np.linspace(20.0, 8_000.0, points)
    phase = (
        -2.0 * np.pi * frequencies * delay_ms / 1000.0
        + np.deg2rad(phase_deg)
        + quadratic_rad_per_hz2 * (frequencies - 4_000.0) ** 2
    )
    return SweepAnalysis(
        frequencies_hz=frequencies,
        magnitude_db=np.zeros(frequencies.size),
        phase_rad=phase,
        group_delay_ms=np.full(frequencies.size, delay_ms),
        impulse_response=np.zeros(64),
        impulse_time_seconds=np.arange(64) / 48_000.0,
        arrival_delay_ms=delay_ms,
        clock_drift_ppm=0.0,
        timing_markers=TimingMarkers(0, 48_000, 48_000, 48_000, 0.0, 1.0, 1.0),
        timing_reference_id="right_cdt",
        timing_session_id=session,
        phase_valid_mask=np.ones(frequencies.size, dtype=bool),
    )


def test_reference_alignment_returns_absolute_delays_and_quantized_phase() -> None:
    result = AnalyzeReferenceAlignment().execute(
        {
            "right_cdt": _analysis(0.0),
            "left_midbass": _analysis(2.0, 30.0),
            "left_sub": _analysis(-1.0, -42.0),
        },
        reference_speaker_id="right_cdt",
        alignment_bands_hz={
            "left_midbass": (300.0, 2_000.0),
            "left_sub": (30.0, 120.0),
        },
        phase_reference_by_speaker={
            "left_midbass": "right_cdt",
            "left_sub": "left_midbass",
        },
    )
    by_id = {item.speaker_id: item for item in result.recommendations}
    assert by_id["right_cdt"].delay_ms == pytest.approx(2.0)
    assert by_id["left_midbass"].delay_ms == pytest.approx(0.0, abs=1e-8)
    assert by_id["left_sub"].delay_ms == pytest.approx(3.0)
    assert by_id["left_midbass"].phase_rotation_deg == 330.0
    assert by_id["left_sub"].phase_rotation_deg == 42.0
    assert all(item.valid_bin_count >= 16 for item in result.recommendations if item.speaker_id != "right_cdt")


def test_reference_alignment_removes_existing_dsp_delay_and_phase() -> None:
    # The target's recorded phase includes 1 ms DSP delay and +24° rotation.
    result = AnalyzeReferenceAlignment().execute(
        {
            "right_cdt": _analysis(0.0, 0.0),
            "left_cdt": _analysis(3.0, 24.0),
        },
        reference_speaker_id="right_cdt",
        alignment_bands_hz={"left_cdt": (500.0, 4_000.0)},
        current_delays_ms={"right_cdt": 0.0, "left_cdt": 1.0},
        current_phase_rotation_deg={"right_cdt": 0.0, "left_cdt": 24.0},
    )
    by_id = {item.speaker_id: item for item in result.recommendations}
    assert by_id["right_cdt"].delay_ms == pytest.approx(2.0, abs=0.01)
    assert by_id["left_cdt"].delay_ms == pytest.approx(0.0, abs=0.01)
    assert by_id["left_cdt"].phase_rotation_deg == 0.0


def test_reference_alignment_rejects_mismatched_timing_sessions() -> None:
    with pytest.raises(ValueError, match="same acoustic timing reference and session"):
        AnalyzeReferenceAlignment().execute(
            {"right_cdt": _analysis(0.0), "left_cdt": _analysis(1.0, session="run-2")},
            reference_speaker_id="right_cdt",
            alignment_bands_hz={"left_cdt": (500.0, 4_000.0)},
        )


def test_reference_alignment_rejects_insufficient_valid_phase_bins() -> None:
    target = _analysis(1.0)
    mask = np.zeros(target.frequencies_hz.size, dtype=bool)
    mask[100:110] = True
    target = SweepAnalysis(
        frequencies_hz=target.frequencies_hz,
        magnitude_db=target.magnitude_db,
        phase_rad=target.phase_rad,
        group_delay_ms=target.group_delay_ms,
        impulse_response=target.impulse_response,
        impulse_time_seconds=target.impulse_time_seconds,
        arrival_delay_ms=target.arrival_delay_ms,
        clock_drift_ppm=target.clock_drift_ppm,
        timing_markers=target.timing_markers,
        timing_reference_id=target.timing_reference_id,
        timing_session_id=target.timing_session_id,
        phase_valid_mask=mask,
    )
    with pytest.raises(ValueError, match="Insufficient contiguous valid phase overlap"):
        AnalyzeReferenceAlignment().execute(
            {"right_cdt": _analysis(0.0), "left_cdt": target},
            reference_speaker_id="right_cdt",
            alignment_bands_hz={"left_cdt": (100.0, 8_000.0)},
        )


def test_reference_alignment_rejects_delay_outside_a10d_range() -> None:
    with pytest.raises(ValueError, match="Awave A10D supports"):
        AnalyzeReferenceAlignment().execute(
            {"right_cdt": _analysis(0.0), "left_cdt": _analysis(20.0)},
            reference_speaker_id="right_cdt",
            alignment_bands_hz={"left_cdt": (500.0, 4_000.0)},
        )



def test_reference_alignment_interpolates_different_sweep_fft_grids() -> None:
    result = AnalyzeReferenceAlignment().execute(
        {
            "right_cdt": _analysis(0.0, points=4_000),
            "left_cdt": _analysis(2.0, 24.0, points=3_800),
        },
        reference_speaker_id="right_cdt",
        alignment_bands_hz={"left_cdt": (500.0, 4_000.0)},
    )
    by_id = {item.speaker_id: item for item in result.recommendations}
    assert by_id["right_cdt"].delay_ms == pytest.approx(2.0, abs=0.02)
    assert by_id["left_cdt"].delay_ms == pytest.approx(0.0, abs=0.02)
    assert by_id["left_cdt"].phase_rotation_deg == 336.0


def test_reference_alignment_rejects_non_linear_phase_that_cannot_be_aligned_broadband() -> None:
    with pytest.raises(ValueError, match="остаточная ошибка"):
        AnalyzeReferenceAlignment().execute(
            {
                "right_cdt": _analysis(0.0),
                "left_cdt": _analysis(1.0, quadratic_rad_per_hz2=1.0e-6),
            },
            reference_speaker_id="right_cdt",
            alignment_bands_hz={"left_cdt": (500.0, 4_000.0)},
        )
