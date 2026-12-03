import uuid

import numpy as np

from awavesq.application.use_cases.project import LoadProject, SaveProject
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
