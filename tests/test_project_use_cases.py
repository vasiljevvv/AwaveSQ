import uuid

import numpy as np

from awavesq.application.use_cases.project import LoadProject, SaveProject
from awavesq.application.use_cases.target_curve import StoreTargetCurve
from awavesq.core.target_curves import TargetCurve
from awavesq.domain.project import Project, ProjectMeasurement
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
