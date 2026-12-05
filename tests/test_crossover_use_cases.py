import numpy as np

from awavesq.application.use_cases.crossover import (
    AnalyzeAcousticBandpass,
    AnalyzeAcousticCrossover,
)
from awavesq.core.filters import frequency_response, high_pass, low_pass, magnitude_db


def test_single_edge_application_use_case_returns_iir_solution() -> None:
    frequencies = np.geomspace(100.0, 18_000.0, 500)
    sections = (high_pass(48_000, 1_000.0), high_pass(48_000, 1_000.0))
    measured = magnitude_db(frequency_response(sections, frequencies, 48_000))
    result = AnalyzeAcousticCrossover().execute(
        frequencies, measured, 48_000, 1_000.0,
        reference_band_hz=(3_000.0, 8_000.0),
    )
    assert result.success
    assert len(result.filters) == 2


def test_joint_bandpass_application_use_case_returns_iir_solution() -> None:
    frequencies = np.geomspace(100.0, 18_000.0, 700)
    sections = (
        high_pass(48_000, 500.0),
        high_pass(48_000, 500.0),
        low_pass(48_000, 4_000.0),
        low_pass(48_000, 4_000.0),
    )
    measured = magnitude_db(frequency_response(sections, frequencies, 48_000))
    result = AnalyzeAcousticBandpass().execute(
        frequencies, measured, 48_000, 500.0, 4, 4_000.0, 4,
        reference_band_hz=(1_000.0, 2_500.0),
    )
    assert result.success
    assert len(result.filters) == 4
    assert result.error_rms_db < 0.5
