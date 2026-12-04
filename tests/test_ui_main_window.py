from __future__ import annotations

import asyncio
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

import numpy as np
from PySide6.QtWidgets import QApplication, QLabel

from awavesq.application.project_session import ActiveProjectSession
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
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())

    assert window.active_project is None
    assert window.save_button.isEnabled() is False
    assert window.audio_status_label.text() == "Audio I/O: не подключено"
    assert window.calibration_status_label.text() == "Калибровка: не выбрана"
    assert window.dsp_status_label.text() == "DSP: не подключён"
    assert window.measurements_table.rowCount() == 0
    assert window.profiles_table.rowCount() == 0
    assert window.targets_table.rowCount() == 0

    window.close()


def test_main_window_saves_and_reopens_project_archive(application, tmp_path) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    measurement = ProjectMeasurement(
        measurement_id="e4f2c8a4-c64e-4e8d-a5a2-f1e7a9e3a1c8",
        name="Front left MMM",
        kind="mmm",
        sample_rate_hz=48_000,
        sample_count=65_536,
        channel_count=1,
    )
    project = Project(name="UNI-S SQ", measurements=(measurement,))
    arrays = {measurement.measurement_id: np.zeros(measurement.sample_count, dtype=np.float64)}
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
        reopened._measurement_arrays[measurement.measurement_id],
        arrays[measurement.measurement_id],
    )

    window.close()
    reopened.close()


def test_navigation_switches_project_pages(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())

    window.navigation.setCurrentRow(2)
    assert window.pages.currentIndex() == 2

    window.navigation.setCurrentRow(4)
    assert window.pages.currentIndex() == 4

    window.close()



def test_navigation_exposes_all_primary_workspaces(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())

    assert window.navigation.count() == 8
    assert window.pages.count() == 8
    assert [window.navigation.item(index).text() for index in range(8)] == [
        "Обзор",
        "Измерения",
        "Анализ",
        "Эквализация",
        "Сведение полос",
        "DSP",
        "Данные проекта",
        "AI-ассистент",
    ]

    window.close()


def test_context_inspector_tracks_selected_workspace(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())

    assert window.inspector_heading.text() == "Обзор проекта"
    assert window.inspector_dock.isHidden() is False

    window.navigation.setCurrentRow(3)
    assert window.pages.currentIndex() == 3
    assert window.inspector_heading.text() == "Параметры эквализации"

    window.close()


def test_measurement_workspace_does_not_claim_hardware_is_connected(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    window.navigation.setCurrentRow(1)

    page_text = " ".join(
        label.text() for label in window.pages.currentWidget().findChildren(QLabel)
    )
    assert "не подключены" in page_text
    assert window.measurements_table.rowCount() == 0

    window.close()


def test_analysis_workspace_starts_without_demo_measurements(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    window.navigation.setCurrentRow(2)

    page_text = " ".join(
        label.text() for label in window.pages.currentWidget().findChildren(QLabel)
    )
    assert "Нет выбранного измерения" in page_text
    assert "Демонстрационные трассы не подставляются" in page_text

    window.close()


def test_main_window_publishes_active_project_to_shared_session(application) -> None:
    session = ActiveProjectSession()
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage(), project_session=session)
    project = Project(name="Shared context")

    window._set_project(project, {}, None)

    assert asyncio.run(session.get_active_project()) is project
    window.close()
