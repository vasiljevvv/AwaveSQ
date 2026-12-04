import uuid

import numpy as np

from awavesq.application.use_cases.project import LoadProject, SaveProject
from awavesq.application.use_cases.store_autoeq_result import StoreAutoEqResult
from awavesq.application.use_cases.target_curve import StoreTargetCurve
from awavesq.core.autoeq import AutoEqResult
from awavesq.core.target_curves import TargetCurve
from awavesq.domain.project import Project, ProjectMeasurement, ProjectTargetCurve
from awavesq.infrastructure.project_archive import load_project, save_project
from awavesq.infrastructure.project_storage import ProjectArchiveStorage


def test_project_storage_use_cases_round_trip(tmp_path) -> None:
    measurement_id = str(uuid.uuid4())
    project = Project(
        "Car audio session",
        measurements=(ProjectMeasurement(measurement_id, "Left CDT", "mmm", 48_000, 128, 1),),
    )
    values = np.linspace(-10.0, 10.0, 128)
    storage = ProjectArchiveStorage()
    path = tmp_path / "session.awavesq"

    saved_path = SaveProject(storage).execute(project, {measurement_id: values}, path)
    restored_project, restored_arrays = LoadProject(storage).execute(saved_path)

    assert restored_project == project
    np.testing.assert_array_equal(restored_arrays[measurement_id], values)


def test_store_target_curve_adds_immutable_project_value() -> None:
    project = Project("Target test")
    target = TargetCurve(
        np.array([20.0, 100.0, 1_000.0, 10_000.0]),
        np.array([8.0, 4.0, 0.0, 2.0]),
        name="Cabin reference",
    )

    updated = StoreTargetCurve().execute(project, target)

    assert len(updated.target_curves) == 1
    stored = updated.target_curves[0]
    assert stored.name == "Cabin reference"
    assert stored.frequencies_hz == (20.0, 100.0, 1_000.0, 10_000.0)
    assert stored.levels_db == (8.0, 4.0, 0.0, 2.0)
    assert updated.modified_at >= project.modified_at
    assert project.target_curves == ()


def test_store_target_curve_rejects_wrong_types() -> None:
    import pytest

    with pytest.raises(TypeError, match="project must be a Project"):
        StoreTargetCurve().execute("not a project", TargetCurve(
            np.array([20.0, 100.0]), np.array([1.0, 0.0])
        ))



def test_store_autoeq_result_persists_provenance_filters_and_response_trace(tmp_path) -> None:
    source_id = str(uuid.uuid4())
    target_id = str(uuid.uuid4())
    project = Project(
        "AutoEQ session",
        measurements=(
            ProjectMeasurement(source_id, "Left CDT measurement", "response", 48_000, 32, 1),
        ),
        target_curves=(
            ProjectTargetCurve(target_id, "Reference", (20.0, 20_000.0), (6.0, 2.0)),
        ),
    )
    source_array = np.zeros(32, dtype=np.float64)
    grid = np.geomspace(20.0, 20_000.0, 64)
    measured = np.linspace(5.0, 1.0, 64)
    target = np.linspace(6.0, 2.0, 64)
    corrected = measured + 0.5
    residual = corrected - target
    result = AutoEqResult(
        frequencies_hz=grid,
        measured_smoothed_db=measured,
        target_db=target,
        corrected_db=corrected,
        residual_db=residual,
        filters=(),
        initial_rms_error_db=1.0,
        final_rms_error_db=0.5,
        peak_boost_db=30.0,
        recommended_preamp_db=-30.0,
        converged=True,
        optimizer_evaluations=12,
    )

    updated, arrays = StoreAutoEqResult().execute(
        project, result, {source_id: source_array}, source_id, target_id
    )
    assert len(updated.autoeq_results) == 1
    stored = updated.autoeq_results[0]
    assert stored.source_measurement_id == source_id
    assert stored.target_curve_id == target_id
    assert stored.response_measurement_id in arrays
    assert stored.recommended_preamp_db == -30.0
    assert arrays[stored.response_measurement_id].shape == (64, 5)
    np.testing.assert_array_equal(arrays[stored.response_measurement_id][:, 0], grid)

    path = save_project(updated, arrays, tmp_path / "autoeq.awavesq")
    restored_project, restored_arrays = load_project(path)
    assert restored_project == updated
    np.testing.assert_array_equal(
        restored_arrays[stored.response_measurement_id],
        arrays[stored.response_measurement_id],
    )


def test_store_autoeq_result_rejects_missing_target_link() -> None:
    source_id = str(uuid.uuid4())
    project = Project(
        "AutoEQ session",
        measurements=(ProjectMeasurement(source_id, "source", "response", 48_000, 16, 1),),
    )
    grid = np.geomspace(20.0, 20_000.0, 16)
    zeros = np.zeros(16)
    result = AutoEqResult(
        grid, zeros, zeros, zeros, zeros, (), 0.0, 0.0, 0.0, 0.0, True, 0
    )
    import pytest

    with pytest.raises(ValueError, match="Target curve does not exist"):
        StoreAutoEqResult().execute(
            project, result, {source_id: np.zeros(16)}, source_id, str(uuid.uuid4())
        )

def test_store_autoeq_result_preserves_invalid_frequency_gaps(tmp_path) -> None:
    source_id = str(uuid.uuid4())
    target_id = str(uuid.uuid4())
    project = Project(
        "AutoEQ invalid-bin session",
        measurements=(
            ProjectMeasurement(source_id, "MMM measurement", "mmm", 48_000, 32, 1),
        ),
        target_curves=(
            ProjectTargetCurve(target_id, "Reference", (20.0, 20_000.0), (6.0, 2.0)),
        ),
    )
    grid = np.geomspace(20.0, 20_000.0, 64)
    measured = np.linspace(5.0, 1.0, 64)
    target = np.linspace(6.0, 2.0, 64)
    corrected = measured + 0.5
    residual = corrected - target
    valid_mask = np.ones(64, dtype=bool)
    valid_mask[20:25] = False
    measured[~valid_mask] = np.nan
    corrected[~valid_mask] = np.nan
    residual[~valid_mask] = np.nan
    result = AutoEqResult(
        frequencies_hz=grid,
        measured_smoothed_db=measured,
        target_db=target,
        corrected_db=corrected,
        residual_db=residual,
        filters=(),
        initial_rms_error_db=1.0,
        final_rms_error_db=0.5,
        peak_boost_db=0.5,
        recommended_preamp_db=-0.5,
        converged=True,
        optimizer_evaluations=12,
        valid_mask=valid_mask,
    )

    updated, arrays = StoreAutoEqResult().execute(
        project, result, {source_id: np.zeros(32)}, source_id, target_id
    )
    stored = updated.autoeq_results[0]
    response = arrays[stored.response_measurement_id]
    assert stored.valid_mask == tuple(valid_mask)
    assert response.shape == (64, 5)
    assert np.all(np.isfinite(response))
    assert np.all(response[~valid_mask, 1] == 0.0)
    assert np.all(response[~valid_mask, 3:] == 0.0)
    np.testing.assert_array_equal(response[valid_mask, 1], measured[valid_mask])

    path = save_project(updated, arrays, tmp_path / "autoeq-invalid-bins.awavesq")
    restored_project, restored_arrays = load_project(path)
    restored = restored_project.autoeq_results[0]
    assert restored.valid_mask == tuple(valid_mask)
    np.testing.assert_array_equal(
        restored_arrays[stored.response_measurement_id], response
    )

def test_store_autoeq_result_rejects_preamp_beyond_a10d_attenuation_limit() -> None:
    source_id = str(uuid.uuid4())
    target_id = str(uuid.uuid4())
    project = Project(
        "AutoEQ preamp limit",
        measurements=(ProjectMeasurement(source_id, "source", "response", 48_000, 16, 1),),
        target_curves=(ProjectTargetCurve(target_id, "target", (20.0, 20_000.0), (0.0, 0.0)),),
    )
    grid = np.geomspace(20.0, 20_000.0, 16)
    zeros = np.zeros(16)
    result = AutoEqResult(
        grid, zeros, zeros, zeros, zeros, (), 0.0, 0.0, 60.1, -60.1, True, 0
    )
    with pytest.raises(ValueError, match="range -60..0 dB"):
        StoreAutoEqResult().execute(
            project, result, {source_id: np.zeros(16)}, source_id, target_id
        )

