import json
import os
import uuid

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from awavesq.domain.autoeq import AutoEqSettings  # noqa: E402
from awavesq.domain.dsp import DspEqBand  # noqa: E402
from awavesq.domain.project import (  # noqa: E402
    Project, ProjectAutoEqResult, ProjectMeasurement, ProjectTargetCurve,
)
from awavesq.domain.system_configuration import (  # noqa: E402
    SpeakerPosition, SpeakerSide, SpeakerType, SystemConfiguration, VehicleSpeaker,
)
from awavesq.infrastructure.project_archive import load_project, save_project  # noqa: E402
from awavesq.ui.dsp_eq_export_panel import DspEqExportPanel  # noqa: E402


@pytest.fixture
def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _project(
    *,
    source_speaker_id: str | None,
    channels: tuple[int, ...] = (1,),
    source_kind: str = "mmm",
    source_metadata_key: str = "speaker_id",
) -> Project:
    speaker_id = str(uuid.uuid4())
    target_id = str(uuid.uuid4())
    source_id = str(uuid.uuid4())
    response_id = str(uuid.uuid4())
    result_id = str(uuid.uuid4())
    speaker = VehicleSpeaker(
        speaker_id=speaker_id,
        name="Front left",
        position=SpeakerPosition.FRONT_PILLAR if len(channels) == 1 else SpeakerPosition.TRUNK,
        side=SpeakerSide.LEFT if len(channels) == 1 else SpeakerSide.CENTER,
        speaker_type=SpeakerType.FULLRANGE if len(channels) == 1 else SpeakerType.SUBWOOFER,
        dsp_channel_ids=channels,
    )
    metadata = (
        json.dumps({source_metadata_key: source_speaker_id})
        if source_speaker_id is not None else None
    )
    source = ProjectMeasurement(
        source_id, f"{source_kind.upper()} source", source_kind, 48_000, 256, 1,
        analysis_metadata_json=metadata,
    )
    response = ProjectMeasurement(
        response_id, "AutoEQ response", "autoeq_response", 48_000, 3, 5,
    )
    target = ProjectTargetCurve(
        target_id, "Target", (20.0, 1_000.0, 20_000.0), (5.0, 0.0, 2.0),
    )
    settings = AutoEqSettings()
    stored_result = ProjectAutoEqResult(
        result_id=result_id,
        name="Front left AutoEQ",
        source_measurement_id=source_id,
        target_curve_id=target_id,
        response_measurement_id=response_id,
        sample_rate_hz=48_000,
        settings=settings,
        filters=(DspEqBand(1_000.0, -2.0, 1.2),),
        initial_rms_error_db=2.0,
        final_rms_error_db=0.5,
        peak_boost_db=1.0,
        recommended_preamp_db=-1.0,
        converged=True,
        optimizer_evaluations=12,
    )
    return Project(
        name="Test",
        measurements=(source, response),
        target_curves=(target,),
        autoeq_results=(stored_result,),
        system_configuration=SystemConfiguration(
            dsp_channel_count=max(channels),
            speakers=(speaker,),
            target_curve_id=target_id,
        ),
    )


def test_export_panel_copies_only_selected_channel_peq(application) -> None:
    project = _project(source_speaker_id="placeholder")
    speaker_id = project.system_configuration.speakers[0].speaker_id
    source = project.measurements[0]
    project = Project(
        name=project.name,
        measurements=(
            source.__class__(
                source.measurement_id, source.name, source.kind, source.sample_rate_hz,
                source.sample_count, source.channel_count,
                analysis_metadata_json=json.dumps({"speaker_id": speaker_id}),
            ),
            project.measurements[1],
        ),
        target_curves=project.target_curves,
        autoeq_results=project.autoeq_results,
        system_configuration=project.system_configuration,
    )
    panel = DspEqExportPanel()
    panel.set_project(project)

    assert panel.copy_button.isEnabled()
    panel.copy_button.click()
    assert QApplication.clipboard().text() == (
        "Type\tFrequency (Hz)\tGain (dB)\tQ\nPEQ\t1000.0\t-2.0\t1.2"
    )
    assert "не включены" in panel.status_label.text()
    panel.close()


def test_export_panel_blocks_mismatched_source_speaker(application) -> None:
    panel = DspEqExportPanel()
    panel.set_project(_project(source_speaker_id=str(uuid.uuid4())))

    assert not panel.copy_button.isEnabled()
    assert "Блокировка" in panel.status_label.text()
    panel.close()


def test_export_panel_requires_explicit_confirmation_without_source_identity(application) -> None:
    panel = DspEqExportPanel()
    panel.set_project(_project(source_speaker_id=None))

    assert not panel.copy_button.isEnabled()
    panel.confirm_mapping_checkbox.setChecked(True)
    assert panel.copy_button.isEnabled()
    panel.close()


def test_export_panel_offers_each_channel_of_dual_channel_subwoofer(application) -> None:
    project = _project(source_speaker_id="placeholder", channels=(7, 8))
    speaker_id = project.system_configuration.speakers[0].speaker_id
    source = project.measurements[0]
    source = ProjectMeasurement(
        source.measurement_id, source.name, source.kind, source.sample_rate_hz,
        source.sample_count, source.channel_count,
        analysis_metadata_json=json.dumps({"speaker_id": speaker_id}),
    )
    project = Project(
        name=project.name,
        measurements=(source, project.measurements[1]),
        target_curves=project.target_curves,
        autoeq_results=project.autoeq_results,
        system_configuration=project.system_configuration,
    )
    panel = DspEqExportPanel()
    panel.set_project(project)

    assert panel.channel_combo.count() == 2
    assert panel.channel_combo.itemData(0) == 7
    assert panel.channel_combo.itemData(1) == 8
    panel.close()

def test_export_panel_preserves_selection_and_confirmation_on_project_refresh(application) -> None:
    project = _project(source_speaker_id=None, channels=(7, 8))
    panel = DspEqExportPanel()
    panel.set_project(project)
    result_id = panel.result_combo.currentData()
    speaker_id = panel.speaker_combo.currentData()
    panel.channel_combo.setCurrentIndex(1)
    panel.confirm_mapping_checkbox.setChecked(True)

    # Main-window refreshes can pass a newly-created Project instance with the
    # same persisted identities; the panel must not silently reset the workflow.
    panel.set_project(project)

    assert panel.result_combo.currentData() == result_id
    assert panel.speaker_combo.currentData() == speaker_id
    assert panel.channel_combo.currentData() == 8
    assert panel.confirm_mapping_checkbox.isChecked()
    assert panel.copy_button.isEnabled()
    panel.close()



def _with_source_identity(project: Project, key: str, speaker_id: str) -> Project:
    source = project.measurements[0]
    updated_source = ProjectMeasurement(
        source.measurement_id, source.name, source.kind, source.sample_rate_hz,
        source.sample_count, source.channel_count,
        analysis_metadata_json=json.dumps({key: speaker_id}),
    )
    return Project(
        name=project.name,
        measurements=(updated_source, *project.measurements[1:]),
        target_curves=project.target_curves,
        autoeq_results=project.autoeq_results,
        system_configuration=project.system_configuration,
    )


def test_sweep_measured_speaker_id_confirms_export_mapping(application) -> None:
    project = _project(
        source_speaker_id="placeholder",
        source_kind="sweep",
        source_metadata_key="measured_speaker_id",
    )
    speaker_id = project.system_configuration.speakers[0].speaker_id
    project = _with_source_identity(project, "measured_speaker_id", speaker_id)
    panel = DspEqExportPanel()
    panel.set_project(project)

    assert panel.source_label.text().endswith("(sweep)")
    assert panel.copy_button.isEnabled()
    panel.close()


def test_refresh_does_not_fallback_when_selected_result_was_removed(application) -> None:
    from dataclasses import replace

    project = _project(source_speaker_id=None)
    panel = DspEqExportPanel()
    panel.set_project(project)
    panel.confirm_mapping_checkbox.setChecked(True)
    updated = replace(project, autoeq_results=())

    panel.set_project(updated)

    assert panel.result_combo.currentData() is None
    assert not panel.copy_button.isEnabled()
    assert not panel.confirm_mapping_checkbox.isChecked()
    panel.close()


def test_refresh_does_not_fallback_when_selected_speaker_was_removed(application) -> None:
    from dataclasses import replace

    project = _project(source_speaker_id=None)
    panel = DspEqExportPanel()
    panel.set_project(project)
    panel.confirm_mapping_checkbox.setChecked(True)
    configuration = replace(project.system_configuration, speakers=())
    updated = replace(project, system_configuration=configuration)

    panel.set_project(updated)

    assert panel.speaker_combo.currentData() is None
    assert panel.channel_combo.count() == 0
    assert not panel.copy_button.isEnabled()
    assert not panel.confirm_mapping_checkbox.isChecked()
    panel.close()


def test_refresh_does_not_fallback_when_selected_channel_was_removed(application) -> None:
    from dataclasses import replace

    project = _project(source_speaker_id=None, channels=(7, 8))
    panel = DspEqExportPanel()
    panel.set_project(project)
    panel.channel_combo.setCurrentIndex(1)
    panel.confirm_mapping_checkbox.setChecked(True)
    speaker = project.system_configuration.speakers[0]
    updated_speaker = replace(speaker, dsp_channel_ids=(7,))
    configuration = replace(
        project.system_configuration, speakers=(updated_speaker,)
    )
    updated = replace(project, system_configuration=configuration)

    panel.set_project(updated)

    assert panel.result_combo.currentData() == project.autoeq_results[0].result_id
    assert panel.speaker_combo.currentData() == speaker.speaker_id
    assert panel.channel_combo.currentData() is None
    assert not panel.copy_button.isEnabled()
    panel.close()



@pytest.mark.parametrize(
    ("source_kind", "metadata_key"),
    [("mmm", "speaker_id"), ("sweep", "measured_speaker_id")],
)
def test_measurement_mapping_and_autoeq_export_survive_archive_round_trip(
    tmp_path, application, source_kind: str, metadata_key: str
) -> None:
    from dataclasses import replace

    project = _project(
        source_speaker_id="placeholder",
        source_kind=source_kind,
        source_metadata_key=metadata_key,
        channels=(7, 8),
    )
    raw_source = project.measurements[0]
    speaker_id = project.system_configuration.speakers[0].speaker_id
    analysis_kind = "mmm_analysis" if source_kind == "mmm" else "sweep_analysis"
    analysis_response = ProjectMeasurement(
        measurement_id=str(uuid.uuid4()),
        name=f"{source_kind.upper()} analysis response",
        kind="response",
        sample_rate_hz=48_000,
        sample_count=2,
        channel_count=7,
        source_measurement_id=raw_source.measurement_id,
        data_role=analysis_kind,
        analysis_metadata_json=json.dumps({metadata_key: speaker_id}),
    )
    stored_result = replace(
        project.autoeq_results[0],
        source_measurement_id=analysis_response.measurement_id,
    )
    project = Project(
        name=project.name,
        measurements=(
            raw_source,
            analysis_response,
            project.measurements[1],
        ),
        target_curves=project.target_curves,
        autoeq_results=(stored_result,),
        system_configuration=project.system_configuration,
    )
    arrays = {
        project.measurements[0].measurement_id: np.zeros(256, dtype=np.float64),
        project.measurements[1].measurement_id: np.zeros((2, 7), dtype=np.float64),
        project.measurements[2].measurement_id: np.zeros((3, 5), dtype=np.float64),
    }
    archive_path = save_project(project, arrays, tmp_path / "export-round-trip.awavesq")

    restored, restored_arrays = load_project(archive_path)

    assert restored.autoeq_results == project.autoeq_results
    assert restored.system_configuration == project.system_configuration
    assert restored.measurements[1].analysis_metadata_json == (
        project.measurements[1].analysis_metadata_json
    )
    for measurement_id, expected in arrays.items():
        np.testing.assert_array_equal(restored_arrays[measurement_id], expected)

    panel = DspEqExportPanel()
    panel.set_project(restored)
    assert panel.source_label.text().endswith("(response)")
    assert panel.copy_button.isEnabled()
    assert panel.channel_combo.count() == 2
    panel.close()
