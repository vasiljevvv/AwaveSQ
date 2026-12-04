from __future__ import annotations

import numpy as np
import pytest

from awavesq.core.sweep import SweepAnalysis, TimingMarkers


def _analysis(
    *,
    frequencies: np.ndarray,
    phase_mask: np.ndarray | None,
    group_delay_mask: np.ndarray | None = None,
    group_delay_values: np.ndarray | None = None,
) -> SweepAnalysis:
    markers = TimingMarkers(
        first_sample=100,
        second_sample=1_100,
        expected_separation_samples=1_000,
        observed_separation_samples=1_000,
        drift_ppm=0.0,
        correlation_first=0.99,
        correlation_second=0.98,
    )
    count = frequencies.size
    return SweepAnalysis(
        frequencies_hz=frequencies,
        magnitude_db=np.zeros(count),
        phase_rad=np.zeros(count),
        group_delay_ms=(
            np.arange(count, dtype=np.float64)
            if group_delay_values is None
            else group_delay_values
        ),
        impulse_response=np.array([0.0, 1.0, 0.0]),
        impulse_time_seconds=np.array([0.0, 1 / 48_000, 2 / 48_000]),
        arrival_delay_ms=2.5,
        clock_drift_ppm=0.0,
        timing_markers=markers,
        phase_valid_mask=phase_mask,
        group_delay_valid_mask=group_delay_mask,
    )


def test_group_delay_mask_requires_valid_phase_derivative_stencil() -> None:
    result = _analysis(
        frequencies=np.array([0.0, 100.0, 200.0, 300.0, 400.0]),
        phase_mask=np.array([True, True, False, True, True]),
    )

    assert result.group_delay_valid_mask.tolist() == [False, False, False, False, True]
    assert not result.group_delay_valid_mask.flags.writeable


def test_group_delay_mask_without_phase_mask_still_excludes_dc() -> None:
    result = _analysis(
        frequencies=np.array([0.0, 100.0, 200.0]),
        phase_mask=None,
    )

    assert result.group_delay_valid_mask.tolist() == [False, True, True]


def test_explicit_group_delay_mask_is_type_and_shape_checked() -> None:
    frequencies = np.array([100.0, 200.0, 300.0])
    with pytest.raises(TypeError, match="group-delay validity mask must be boolean"):
        _analysis(
            frequencies=frequencies,
            phase_mask=None,
            group_delay_mask=np.array([1, 1, 1]),
        )
    with pytest.raises(ValueError, match="must match the frequency axis"):
        _analysis(
            frequencies=frequencies,
            phase_mask=None,
            group_delay_mask=np.array([True, True]),
        )


def test_explicit_group_delay_mask_is_intersected_with_phase_support() -> None:
    result = _analysis(
        frequencies=np.array([100.0, 200.0, 300.0, 400.0]),
        phase_mask=np.array([True, False, True, True]),
        group_delay_mask=np.array([True, True, True, True]),
    )

    assert result.group_delay_valid_mask.tolist() == [False, False, False, True]


def test_explicit_group_delay_mask_cannot_validate_nonfinite_or_dc_bins() -> None:
    frequencies = np.array([0.0, 100.0, 200.0])
    result = _analysis(
        frequencies=frequencies,
        phase_mask=None,
        group_delay_mask=np.array([True, True, True]),
        group_delay_values=np.array([1.0, np.nan, 2.0]),
    )

    assert result.group_delay_valid_mask.tolist() == [False, False, True]
