from __future__ import annotations

import os
import uuid

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLabel

from awavesq.domain.project import Project, ProjectTargetCurve
from awavesq.domain.system_configuration import (
    AcousticCrossover,
    CrossoverAlignment,
    CrossoverKind,
    SpeakerPosition,
    SpeakerSide,
    SpeakerType,
    SystemConfiguration,
    VehicleSpeaker,
)
from awavesq.infrastructure.project_storage import ProjectArchiveStorage
from awavesq.ui.main_window import AwaveSQMainWindow, SystemConfigurationDialog, VehicleLayout


@pytest.fixture
def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def configured_project() -> Project:
    target = ProjectTargetCurve(
        target_curve_id=str(uuid.uuid4()),
        name="Reference target",
        frequencies_hz=(20.0, 100.0, 1000.0, 10000.0),
        levels_db=(0.0, 3.0, 2.0, -2.0),
    )
    left_id = str(uuid.uuid4())
    right_id = str(uuid.uuid4())
    speakers = (
        VehicleSpeaker(
            speaker_id=left_id,
            name="Front left midbass",
            position=SpeakerPosition.FRONT_DOOR,
            side=SpeakerSide.LEFT,
            speaker_type=SpeakerType.MIDBASS,
            dsp_channel_ids=(3,),
            acoustic_hpf=AcousticCrossover(
                CrossoverKind.HIGH_PASS, 70.0, CrossoverAlignment.LINKWITZ_RILEY, 24
            ),
        ),
        VehicleSpeaker(
            speaker_id=right_id,
            name="Front right midbass",
            position=SpeakerPosition.FRONT_DOOR,
            side=SpeakerSide.RIGHT,
            speaker_type=SpeakerType.MIDBASS,
            dsp_channel_ids=(4,),
        ),
    )
    return Project(
        name="UI configuration test",
        target_curves=(target,),
        system_configuration=SystemConfiguration(
            dsp_channel_count=8,
            speakers=speakers,
            target_curve_id=target.target_curve_id,
        ),
    )


def test_dsp_workspace_shows_project_speakers_and_channel_usage(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    project = configured_project()
    window._set_project(project, {}, None)

    page = window._build_dsp_configuration_page()

    assert page is not None
    assert window.dsp_configuration_table.rowCount() == 2
    assert window.dsp_configuration_table.item(0, 0).text() == "Front left midbass"
    assert window.dsp_configuration_table.item(0, 1).text() == "midbass"
    assert window.dsp_configuration_table.item(0, 3).text() == "ch3"
    assert window.dsp_configuration_table.columnWidth(0) >= 200
    assert window.dsp_configuration_table.columnWidth(2) >= 150
    assert window.dsp_configuration_rows[2].enabled.isChecked()
    assert window.dsp_configuration_rows[3].enabled.isChecked()
    assert any("Назначено: 2" in label.text() for label in page.findChildren(QLabel))
    window.close()


def test_configuration_editor_restores_existing_routing_and_target(application) -> None:
    project = configured_project()
    configuration = project.system_configuration
    target = project.target_curves[0]
    dialog = SystemConfigurationDialog(
        initial_configuration=configuration,
        initial_target_curve=target,
    )

    assert dialog.channel_count.value() == 8
    left = next(row for row in dialog.rows if row.position is SpeakerPosition.FRONT_DOOR
                and row.side is SpeakerSide.LEFT)
    assert left.enabled.isChecked()
    assert left.channel1.value() == 3
    assert left.speaker_type.currentText() == "midbass"
    assert left.hpf_enabled.isChecked()
    assert left.hpf.value() == 70.0
    assert left.speaker_id == configuration.speakers[0].speaker_id
    assert dialog._loaded_target_curve is target
    dialog.close()



def test_speaker_selectors_use_english_types_and_ch_channel_names(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    window._set_project(configured_project(), {}, None)

    window._refresh_measurement_speaker_options()
    window._refresh_sweep_reference_speaker_options()

    measurement_labels = [
        window.measurement_speaker_combo.itemText(index)
        for index in range(window.measurement_speaker_combo.count())
    ]
    reference_labels = [
        window.sweep_reference_speaker_combo.itemText(index)
        for index in range(window.sweep_reference_speaker_combo.count())
    ]

    assert any("midbass" in label and "DSP ch3" in label for label in measurement_labels)
    assert any("midbass" in label and "DSP ch3" in label for label in reference_labels)
    assert all("широкополосный" not in label for label in measurement_labels)
    window.close()



def test_vehicle_scene_projects_real_3d_anchors_and_orbits_camera(application) -> None:
    vehicle = VehicleLayout(lambda _position, _side: None)
    vehicle.resize(760, 520)
    vehicle.show()
    application.processEvents()

    front_left = vehicle._slot_point(SpeakerPosition.FRONT_DOOR, SpeakerSide.LEFT)
    rear_left = vehicle._slot_point(SpeakerPosition.REAR_DOOR, SpeakerSide.LEFT)
    initial = vehicle._project((0.7, -0.8, 1.2))

    vehicle._yaw += 38.0
    vehicle._pitch += 8.0
    rotated = vehicle._project((0.7, -0.8, 1.2))
    assert rotated[:2] != initial[:2]

    vehicle.zoom_by(1.2)
    zoomed = vehicle._project((0.7, -0.8, 1.2))
    assert zoomed[:2] != rotated[:2]
    assert front_left != rear_left
    assert len(vehicle._SLOTS) == 7
    vehicle.close()


def test_vehicle_speaker_hit_targets_follow_camera_projection(application) -> None:
    vehicle = VehicleLayout(lambda _position, _side: None)
    vehicle.resize(760, 520)
    position = SpeakerPosition.FRONT_PILLAR
    side = SpeakerSide.RIGHT
    first = vehicle._slot_point(position, side)
    vehicle._yaw = 67.0
    vehicle._pitch = 42.0
    second = vehicle._slot_point(position, side)

    assert first != second
    assert second == vehicle._project((0.78, -1.35, 0.88))[:2]
    vehicle.close()
