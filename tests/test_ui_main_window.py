from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

import numpy as np
from PySide6.QtWidgets import QApplication

from awavesq.domain.project import Project, ProjectMeasurement
from awavesq.infrastructure.project_storage import ProjectArchiveStorage
from awavesq.ui.main_window import AwaveSQMainWindow


@pytest.fixture
def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_main_window_starts_without_fabricated_project(application) -> None:
    window = AwaveSQMainWindow()

    assert window.active_project is None
    assert window.save_button.isEnabled() is False
    assert window.measurements_table.rowCount() == 0
    assert window.profiles_table.rowCount() == 0
    assert window.targets_table.rowCount() == 0

    window.close()


def test_main_window_saves_and_reopens_project_archive(application, tmp_path) -> None:
    window = AwaveSQMainWindow()
    measurement = ProjectMeasurement(
        measurement_id="e4f2c8a4-c64e-4e8d-a5a2-f1e7a9e3a1c8",
        name="Front left MMM",
        kind="mmm",
        sample_rate_hz=48_000,
        sample_count=65_536,
        channel_count=1,
    )
    project = Project(name="UNI-S SQ", measurements=(measurement,))
    arrays = {"measurement/e4f2c8a4-c64e-4e8d-a5a2-f1e7a9e3a1c8": np.zeros(32)}
    path = tmp_path / "uni-s.awavesq"

    window._set_project(project, arrays, None)
    assert window.measurements_table.rowCount() == 1
    assert window._save_to_path(path) is True

    reopened = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    assert reopened._open_from_path(path) is True
    assert reopened.active_project == project
    assert reopened.measurements_table.rowCount() == 1
    assert reopened.measurements_table.item(0, 0).text() == "Front left MMM"
    assert np.array_equal(
        reopened._measurement_arrays["measurement/e4f2c8a4-c64e-4e8d-a5a2-f1e7a9e3a1c8"],
        arrays["measurement/e4f2c8a4-c64e-4e8d-a5a2-f1e7a9e3a1c8"],
    )

    window.close()
    reopened.close()


def test_navigation_switches_project_pages(application) -> None:
    window = AwaveSQMainWindow()

    window.navigation.setCurrentRow(2)
    assert window.pages.currentIndex() == 2

    window.navigation.setCurrentRow(4)
    assert window.pages.currentIndex() == 4

    window.close()
