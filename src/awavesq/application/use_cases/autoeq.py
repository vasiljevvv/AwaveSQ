"""Application boundary for the constrained AutoEQ optimizer."""
from __future__ import annotations

import numpy as np

from awavesq.core.autoeq import AutoEqResult, design_auto_eq
from awavesq.core.target_curves import TargetCurve
from awavesq.domain.autoeq import AutoEqSettings
from awavesq.application.use_cases.mmm import MmmAnalysisResult
from awavesq.application.use_cases.noise_preflight import NoisePreflightResult


class AnalyzeAutoEq:
    """Create bounded PEQ suggestions from a measured response and target."""

    def execute(
        self,
        frequencies_hz: np.ndarray,
        measured_response_db: np.ndarray,
        target: TargetCurve,
        settings: AutoEqSettings | None = None,
        valid_mask: np.ndarray | None = None,
        confidence_weights: np.ndarray | None = None,
    ) -> AutoEqResult:
        if settings is None:
            settings = AutoEqSettings()
        return design_auto_eq(
            frequencies_hz,
            measured_response_db,
            target,
            settings,
            valid_mask=valid_mask,
            confidence_weights=confidence_weights,
        )

    def execute_from_mmm(
        self,
        measurement: MmmAnalysisResult,
        target: TargetCurve,
        settings: AutoEqSettings | None = None,
    ) -> AutoEqResult:
        """Design EQ from MMM while preserving its validity and clipping gates."""
        if not isinstance(measurement, MmmAnalysisResult):
            raise TypeError("measurement must be an MmmAnalysisResult.")
        if measurement.input_clipped_fraction > 0.0 or measurement.reference_clipped_fraction > 0.0:
            raise ValueError(
                "AutoEQ отклонён: MMM содержит клиппинг. Повторите измерение "
                "с меньшим уровнем входа/выхода."
            )
        if np.count_nonzero(measurement.valid_mask) < 16:
            raise ValueError(
                "AutoEQ отклонён: в MMM недостаточно достоверных частотных точек."
            )
        noise = measurement.noise_preflight_result
        if (
            not isinstance(noise, NoisePreflightResult)
            or not noise.passed
            or noise.required_margin_db < 30.0
            or noise.total_band_count < 1
            or noise.valid_band_count != noise.total_band_count
        ):
            raise ValueError(
                "AutoEQ отклонён: для MMM требуется успешный SNR preflight "
                "с запасом не менее 30 dB во всех рабочих полосах."
            )
        return self.execute(
            measurement.frequencies_hz,
            measurement.normalized_response_db,
            target,
            settings,
            valid_mask=measurement.valid_mask,
            confidence_weights=measurement.resolution_confidence,
        )
