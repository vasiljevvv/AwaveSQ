"""Application boundary for the constrained AutoEQ optimizer."""
from __future__ import annotations

import numpy as np

from awavesq.core.autoeq import AutoEqResult, design_auto_eq
from awavesq.core.target_curves import TargetCurve
from awavesq.domain.autoeq import AutoEqSettings


class AnalyzeAutoEq:
    """Create bounded PEQ suggestions from a measured response and target."""

    def execute(
        self,
        frequencies_hz: np.ndarray,
        measured_response_db: np.ndarray,
        target: TargetCurve,
        settings: AutoEqSettings | None = None,
        valid_mask: np.ndarray | None = None,
    ) -> AutoEqResult:
        if settings is None:
            settings = AutoEqSettings()
        return design_auto_eq(
            frequencies_hz,
            measured_response_db,
            target,
            settings,
            valid_mask=valid_mask,
        )
