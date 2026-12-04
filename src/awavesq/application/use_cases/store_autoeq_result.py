"""Application use case for persisting an AutoEQ analysis with its provenance."""
from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
import uuid

import numpy as np

from awavesq.core.autoeq import AutoEqResult
from awavesq.domain.autoeq import AutoEqSettings
from awavesq.domain.dsp import DspEqBand
from awavesq.domain.project import Project, ProjectAutoEqResult, ProjectMeasurement


class StoreAutoEqResult:
    """Attach optimizer output and its response trace to a project."""

    def execute(
        self,
        project: Project,
        result: AutoEqResult,
        measurement_arrays: dict[str, np.ndarray],
        source_measurement_id: str,
        target_curve_id: str,
        name: str = "AutoEQ result",
        settings: AutoEqSettings | None = None,
    ) -> tuple[Project, dict[str, np.ndarray]]:
        if not isinstance(project, Project):
            raise TypeError("project must be a Project.")
        if not isinstance(result, AutoEqResult):
            raise TypeError("result must be an AutoEqResult.")
        if settings is None:
            settings = project.autoeq_settings
        if not isinstance(settings, AutoEqSettings):
            raise TypeError("settings must be AutoEqSettings.")
        if source_measurement_id not in {item.measurement_id for item in project.measurements}:
            raise ValueError("Source measurement does not exist in the project.")
        if target_curve_id not in {item.target_curve_id for item in project.target_curves}:
            raise ValueError("Target curve does not exist in the project.")
        if not isinstance(measurement_arrays, dict):
            raise TypeError("measurement_arrays must be a dictionary.")
        if set(measurement_arrays) != {item.measurement_id for item in project.measurements}:
            raise ValueError("Measurement arrays must match project measurement IDs exactly.")

        if len(result.filters) > settings.max_filters:
            raise ValueError("AutoEQ result contains more filters than its settings allow.")
        for item in result.filters:
            if not settings.frequency_min_hz <= item.frequency_hz <= settings.frequency_max_hz:
                raise ValueError("AutoEQ filter frequency is outside the configured range.")
            if not -settings.max_cut_db <= item.gain_db <= settings.max_boost_db:
                raise ValueError("AutoEQ filter gain is outside the configured bounds.")
            if not settings.q_min <= item.q <= settings.q_max:
                raise ValueError("AutoEQ filter Q is outside the configured bounds.")

        columns = (
            result.frequencies_hz,
            result.measured_smoothed_db,
            result.target_db,
            result.corrected_db,
            result.residual_db,
        )
        lengths = {np.asarray(column).size for column in columns}
        if len(lengths) != 1 or any(np.asarray(column).ndim != 1 for column in columns):
            raise ValueError("AutoEQ result traces must be paired one-dimensional arrays.")
        trace = np.column_stack(columns).astype(np.float64, copy=True)
        if result.valid_mask is None:
            valid_mask = np.ones(trace.shape[0], dtype=bool)
        else:
            valid_mask = np.asarray(result.valid_mask)
            if valid_mask.dtype.kind != "b" or valid_mask.ndim != 1 or valid_mask.shape != (trace.shape[0],):
                raise ValueError("AutoEQ result validity mask must match its response trace.")
            valid_mask = valid_mask.copy()
        # Invalid response bins are deliberately NaN in the numerical result.
        # The archive format requires finite arrays, so store finite placeholders
        # and persist the exact mask in ProjectAutoEqResult. Consumers must use
        # that mask rather than interpreting placeholder zeros as measurements.
        trace[~valid_mask, 1] = 0.0
        trace[~valid_mask, 3] = 0.0
        trace[~valid_mask, 4] = 0.0
        if trace.shape[0] < 2 or not np.all(np.isfinite(trace)):
            raise ValueError("AutoEQ result trace must contain at least two finite rows.")
        if np.any(trace[:, 0] <= 0) or np.any(np.diff(trace[:, 0]) <= 0):
            raise ValueError("AutoEQ result frequencies must be positive and strictly increasing.")

        response_id = str(uuid.uuid4())
        result_id = str(uuid.uuid4())
        response_measurement = ProjectMeasurement(
            measurement_id=response_id,
            name=f"{name} response",
            kind="autoeq_response",
            sample_rate_hz=settings.sample_rate_hz,
            sample_count=trace.shape[0],
            channel_count=5,
        )
        stored_result = ProjectAutoEqResult(
            result_id=result_id,
            name=name,
            source_measurement_id=source_measurement_id,
            target_curve_id=target_curve_id,
            response_measurement_id=response_id,
            sample_rate_hz=settings.sample_rate_hz,
            settings=settings,
            filters=tuple(
                DspEqBand(
                    frequency_hz=float(item.frequency_hz),
                    gain_db=float(item.gain_db),
                    q=float(item.q),
                )
                for item in result.filters
            ),
            initial_rms_error_db=float(result.initial_rms_error_db),
            final_rms_error_db=float(result.final_rms_error_db),
            peak_boost_db=float(result.peak_boost_db),
            recommended_preamp_db=float(result.recommended_preamp_db),
            converged=bool(result.converged),
            optimizer_evaluations=int(result.optimizer_evaluations),
            valid_mask=tuple(bool(value) for value in valid_mask),
        )
        previous_modified = datetime.fromisoformat(project.modified_at.replace("Z", "+00:00"))
        modified = max(datetime.now(UTC), previous_modified)
        updated_project = replace(
            project,
            modified_at=modified.isoformat(),
            measurements=project.measurements + (response_measurement,),
            autoeq_results=project.autoeq_results + (stored_result,),
        )
        updated_arrays = dict(measurement_arrays)
        updated_arrays[response_id] = trace
        return updated_project, updated_arrays
