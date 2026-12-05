from __future__ import annotations

import asyncio
import json
import os
import time
import uuid

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QMessageBox
from PySide6.QtTest import QSignalSpy, QTest

from awavesq.application.project_session import ActiveProjectSession
from awavesq.domain.project import Project, ProjectMeasurement, ProjectTargetCurve
from awavesq.domain.system_configuration import (
    SpeakerPosition,
    SpeakerSide,
    SpeakerType,
    SystemConfiguration,
    VehicleSpeaker,
)
from awavesq.core.sweep import SweepAnalysis, TimingMarkers
from awavesq.application.use_cases.mmm import MmmAnalysisResult
from awavesq.application.ports.audio import AudioInputCandidate, AudioOutputDescriptor, UsbMicrophoneDescriptor
from awavesq.infrastructure.project_storage import ProjectArchiveStorage
from awavesq.infrastructure.microphone_calibration_store import MicrophoneCalibrationStore
from awavesq.ui.main_window import AwaveSQMainWindow, SystemConfigurationDialog, _phase_plot_valid_mask
from awavesq.ui.components.xy_plot import XYTrace


@pytest.fixture
def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app




class FakeUsbMicrophonePort:
    def list_microphones(self):
        return (
            UsbMicrophoneDescriptor(
                device_id="SWD\\MMDEVAPI\\USB-MIC",
                name="Eversolo EM-01",
                sample_rates_hz=(48_000, 96_000),
                input_channels=1,
                usb_transport_id="USB\\VID_1234&PID_5678\\SERIAL",
                vendor_id=0x1234,
                product_id=0x5678,
                serial_number="SERIAL",
                manufacturer="Eversolo",
                product="EM-01",
                exclusive_mode_supported=True,
            ),
        )


class FakeAudioOutputPort:
    def list_outputs(self):
        return (
            AudioOutputDescriptor(
                device_id="portaudio:2",
                name="Laptop Speakers",
                sample_rates_hz=(48_000,),
                output_channels=2,
            ),
        )


def test_audio_backend_initialization_error_is_visible(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())

    window.set_audio_backend_error(
        "AudioBackendError: PortAudio initialization failed"
    )

    assert window.audio_status_label.text() == "Audio I/O: ошибка backend"
    assert "PortAudio initialization failed" in window.audio_devices_detail_label.text()
    assert window.usb_microphone_combo.count() == 0
    assert window.audio_output_combo.count() == 0
    window.close()


def test_microphone_discovery_failure_does_not_hide_playback_outputs(application) -> None:
    class FailingMicrophonePort:
        def list_microphones(self):
            raise RuntimeError("PnP enumeration failed")

    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        usb_microphone_port=FailingMicrophonePort(),
        audio_output_port=FakeAudioOutputPort(),
    )

    window._refresh_audio_devices()
    assert window.usb_microphone_combo.count() == 0
    assert window.audio_output_combo.count() == 1
    assert window.audio_output_combo.itemText(0).startswith("Laptop Speakers")
    assert "PnP enumeration failed" in window.audio_devices_detail_label.text()
    window.close()


def test_audio_device_discovery_runs_without_blocking_gui(application) -> None:
    class SlowMicrophonePort(FakeUsbMicrophonePort):
        def list_microphones(self):
            time.sleep(0.15)
            return super().list_microphones()

    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        usb_microphone_port=SlowMicrophonePort(),
        audio_output_port=FakeAudioOutputPort(),
    )

    discovery_finished: list[bool] = []
    window._refresh_audio_devices_async(
        on_finished=lambda: discovery_finished.append(True)
    )
    assert window.audio_status_label.text() == "Audio I/O: поиск устройств…"
    assert window.usb_microphone_combo.count() == 0
    assert not window.refresh_audio_devices_button.isEnabled()

    task = window._audio_discovery_task
    assert task is not None
    finished_spy = QSignalSpy(task.finished)
    deadline = time.monotonic() + 5.0
    while finished_spy.count() == 0 and time.monotonic() < deadline:
        application.processEvents()
        finished_spy.wait(50)
    application.processEvents()
    assert finished_spy.count() == 1
    assert task.wait(1000)

    assert window.usb_microphone_combo.count() == 1
    assert window.audio_output_combo.count() == 1
    assert window.audio_status_label.text().startswith("USB mic: 1")
    assert window.refresh_audio_devices_button.isEnabled()
    assert discovery_finished == [True]
    window.close()


def test_verified_microphone_is_not_relisted_as_unverified_portaudio_alias(application) -> None:
    class VerifiedMicWithRawAlias(FakeUsbMicrophonePort):
        def list_input_candidates(self):
            return (
                AudioInputCandidate(
                    device_id="portaudio:4",
                    name="Microphone (Eversolo EM-01)",
                    host_api="Windows WASAPI",
                    input_channels=1,
                    default_sample_rate_hz=48_000,
                ),
            )

    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        usb_microphone_port=VerifiedMicWithRawAlias(),
        audio_output_port=FakeAudioOutputPort(),
    )

    window._refresh_audio_devices()

    assert window.usb_microphone_combo.count() == 1
    assert window.usb_microphone_combo.currentData() == "SWD\\MMDEVAPI\\USB-MIC"
    assert "USB не подтверждён" not in window.usb_microphone_combo.itemText(0)
    assert window._selected_microphone_descriptor() is not None
    assert window._selected_input_candidate() is None
    window.close()


def test_unverified_portaudio_inputs_remain_selectable_but_untrusted(application) -> None:
    class RawInputPort:
        def list_microphones(self):
            return ()

        def list_input_candidates(self):
            return (
                AudioInputCandidate(
                    device_id="portaudio:4",
                    name="Microphone (Eversolo EM-01)",
                    host_api="Windows MME",
                    input_channels=1,
                    default_sample_rate_hz=48_000,
                ),
            )

        def diagnose_microphone_discovery(self):
            return "USB PnP identity match: 0"

    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        usb_microphone_port=RawInputPort(),
        audio_output_port=FakeAudioOutputPort(),
    )

    window._refresh_audio_devices()

    assert window.usb_microphone_combo.count() == 1
    assert "Microphone (Eversolo EM-01)" in window.usb_microphone_combo.itemText(0)
    assert "USB не подтверждён" in window.usb_microphone_combo.itemText(0)
    assert window.usb_microphone_combo.model().item(0).isEnabled()
    window.usb_microphone_combo.setCurrentIndex(0)
    assert window.usb_microphone_combo.currentData() == "portaudio:4"
    assert window._selected_input_candidate().device_id == "portaudio:4"
    assert window._selected_microphone_descriptor() is None
    assert "USB-идентичность пока не подтверждена" in window.microphone_calibration_detail_label.text()
    assert window.calibration_status_label.text() == "Калибровка: не назначена"
    assert "Входов PortAudio: 1" in window.audio_devices_detail_label.text()
    window.close()


def test_empty_microphone_list_exposes_raw_discovery_diagnostics(application) -> None:
    class EmptyMicrophonePort:
        def list_microphones(self):
            return ()

        def diagnose_microphone_discovery(self):
            return "PortAudio[0]: Microphone (EM-01) | 1 ch | Windows WASAPI"

    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        usb_microphone_port=EmptyMicrophonePort(),
        audio_output_port=FakeAudioOutputPort(),
    )

    window._refresh_audio_devices()

    assert window.usb_microphone_combo.count() == 0
    assert "Microphone (EM-01)" in window.audio_devices_detail_label.toolTip()
    assert "Microphone (EM-01)" in window.audio_devices_detail_label.text()
    assert window.audio_devices_detail_label.maximumHeight() >= 120
    window.close()


def test_measurement_workspace_is_compact_and_has_no_page_scroll_area(application) -> None:
    from PySide6.QtWidgets import QScrollArea

    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    page = window.pages.widget(1)
    assert page.findChildren(QScrollArea) == []
    assert window.measurement_preparation_panel.readiness.maximumHeight() <= 36
    assert window.measurement_speaker_combo.count() == 5
    assert window.measurements_table.columnWidth(0) >= 200
    assert window.measurements_table.columnWidth(2) >= 150
    assert window.measurement_speaker_combo.currentData() == "class:fullrange"
    assert window._measurement_speaker_options["class:fullrange"][1] == "fullrange"
    assert "DSP-выходы программа пока не переключает" in window.measurement_speaker_hint.text()
    assert window.sweep_reference_speaker_combo.count() == 2
    assert window.sweep_reference_speaker_combo.currentData() == "channel:right"
    assert window.sweep_reference_speaker_combo.isHidden()
    assert window.new_sweep_session_button.isHidden()
    assert window.sweep_session_hint.isHidden()
    assert window.audio_devices_detail_label.maximumHeight() <= 34
    assert window.microphone_calibration_detail_label.maximumHeight() <= 34
    assert window.measurement_preflight_label.maximumHeight() <= 34
    window.close()





def test_mmm_speaker_selector_uses_project_system_configuration(application) -> None:
    target_id = str(uuid.uuid4())
    target = ProjectTargetCurve(
        target_id, "Flat", (20.0, 20_000.0), (0.0, 0.0)
    )
    speakers = (
        VehicleSpeaker(
            str(uuid.uuid4()), "Right fullrange", SpeakerPosition.FRONT_PILLAR,
            SpeakerSide.RIGHT, SpeakerType.FULLRANGE, (1,),
        ),
        VehicleSpeaker(
            str(uuid.uuid4()), "Left midbass", SpeakerPosition.FRONT_DOOR,
            SpeakerSide.LEFT, SpeakerType.MIDBASS, (2,),
        ),
        VehicleSpeaker(
            str(uuid.uuid4()), "Subwoofer", SpeakerPosition.TRUNK,
            SpeakerSide.CENTER, SpeakerType.SUBWOOFER, (3, 4),
        ),
    )
    configuration = SystemConfiguration(4, speakers, target_id)
    project = Project(
        "Speaker selection",
        target_curves=(target,),
        system_configuration=configuration,
    )
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    window._project = project
    window._refresh()

    combo = window.measurement_speaker_combo
    assert combo.count() == 3
    assert "DSP ch1" in combo.itemText(0)
    assert "DSP ch3 / ch4" in combo.itemText(2)
    reference_combo = window.sweep_reference_speaker_combo
    assert reference_combo.count() == 2
    reference_key = f"reference:{speakers[0].speaker_id}"
    assert reference_combo.currentData() == reference_key
    assert window._sweep_reference_speaker_options[reference_key] == (
        speakers[0].speaker_id, "Right fullrange", "right"
    )
    midbass_key = f"speaker:{speakers[1].speaker_id}"
    midbass_index = combo.findData(midbass_key)
    assert midbass_index == 1
    combo.setCurrentIndex(midbass_index)
    assert combo.currentData() == midbass_key
    assert window._measurement_speaker_options[midbass_key][:3] == (
        speakers[1].speaker_id, "midbass", "Left midbass"
    )
    assert window._measurement_speaker_options[midbass_key][-1] == "left"
    assert window._measurement_speaker_options["speaker:" + speakers[0].speaker_id][-1] == "right"

    combo.setCurrentIndex(combo.findData(f"speaker:{speakers[0].speaker_id}"))
    window.measurement_mode_combo.setCurrentIndex(1)
    assert combo.isEnabled()
    assert combo.currentData() == midbass_key
    assert reference_combo.isEnabled()
    assert not reference_combo.isHidden()
    assert window.new_sweep_session_button.isEnabled()
    assert not window.new_sweep_session_button.isHidden()
    assert not window.sweep_session_hint.isHidden()
    context = ("output", "microphone", "reference")
    first_session = window._sweep_session_for_context(context)
    assert window._sweep_session_for_context(context) == first_session
    changed_session = window._sweep_session_for_context(context + ("changed",))
    assert changed_session != first_session
    window._start_new_sweep_session()
    reset_session = window._sweep_session_for_context(context + ("changed",))
    assert reset_session != changed_session
    window.measurement_mode_combo.setCurrentIndex(0)
    assert combo.isEnabled()
    assert not reference_combo.isEnabled()
    assert reference_combo.isHidden()
    assert not window.new_sweep_session_button.isEnabled()
    assert window.new_sweep_session_button.isHidden()
    assert window.sweep_session_hint.isHidden()
    window.close()


def test_measurement_workspace_lists_usb_mic_and_independent_playback(application) -> None:
    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        usb_microphone_port=FakeUsbMicrophonePort(),
        audio_output_port=FakeAudioOutputPort(),
    )

    window._refresh_audio_devices()
    assert window.usb_microphone_combo.count() == 1
    assert window.audio_output_combo.count() == 1
    assert "Eversolo EM-01" in window.usb_microphone_combo.currentText()
    assert "WASAPI Exclusive: OK" in window.usb_microphone_combo.currentText()
    assert "USB 1234:5678" in window.usb_microphone_combo.currentText()
    assert "S/N SERIAL" in window.usb_microphone_combo.currentText()
    assert window.selected_audio_device_ids() == (
        "SWD\\MMDEVAPI\\USB-MIC",
        "portaudio:2",
    )
    assert "USB-микрофонов: 1" in window.audio_devices_detail_label.text()
    assert "Eversolo EM-01: 1" in window.audio_devices_detail_label.text()
    assert "аудиопотоки открываются только при старте mmm или sweep" in window.audio_status_label.toolTip().casefold()

    window.close()


def test_measurement_workspace_refresh_handles_device_enumeration_error(application) -> None:
    class FailingUsbPort:
        def list_microphones(self):
            raise RuntimeError("PnP enumeration failed")

    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        usb_microphone_port=FailingUsbPort(),
        audio_output_port=FakeAudioOutputPort(),
    )
    window._refresh_audio_devices()
    assert "PnP enumeration failed" in window.audio_devices_detail_label.text()
    assert window.audio_status_label.text() == "Audio I/O: частичная ошибка обнаружения"
    window.close()


def test_main_window_starts_without_fabricated_project(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())

    assert window.active_project is None
    assert window.save_button.isEnabled() is False
    assert window.audio_status_label.text() == "Audio I/O: не подключено"
    assert window.calibration_status_label.text() == "Калибровка: не выбрана"
    assert window.dsp_status_label.text() == "DSP: не подключён"
    assert window.measurements_table.rowCount() == 0
    assert window.profiles_table is None
    assert window.targets_table is None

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


def test_secondary_workspaces_are_created_only_when_first_opened(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())

    assert window.pages.count() == 8
    assert window.dsp_eq_export_panel is None
    assert window.profiles_table is None
    assert window.targets_table is None
    assert all(
        window.pages.widget(index).objectName() == "lazyWorkspacePlaceholder"
        for index in range(3, 8)
    )

    # Opening a project before the secondary pages exist must remain safe.
    window._set_project(Project(name="Lazy workspace refresh"), {}, None)

    for index in range(3, 8):
        window.navigation.setCurrentRow(index)
        assert window.pages.currentIndex() == index
        assert window.pages.widget(index).objectName() != "lazyWorkspacePlaceholder"

    assert window.dsp_eq_export_panel is not None
    assert window.profiles_table is not None
    assert window.targets_table is not None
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

    assert window.analysis_plot.traces == ()
    assert window.analysis_plot.accessibleName() == (
        "График амплитудно-частотной характеристики"
    )

    window.close()


def test_main_window_publishes_active_project_to_shared_session(application) -> None:
    session = ActiveProjectSession()
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage(), project_session=session)
    project = Project(name="Shared context")

    window._set_project(project, {}, None)

    assert asyncio.run(session.get_active_project()) is project
    window.close()



def test_analysis_plot_renders_application_mmm_result_and_quality_summary(application) -> None:
    from awavesq.application.use_cases.mmm import AnalyzeMmm
    from awavesq.domain.measurement import MmmSettings

    rng = np.random.default_rng(20261214)
    reference = rng.normal(0.0, 0.1, 48_000 * 2)
    result = AnalyzeMmm().execute(
        0.5 * reference,
        reference,
        MmmSettings(segment_length_samples=4_096, hop_length_samples=2_048),
    )
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    window.display_mmm_result(result, label="Front left MMM")

    assert len(window.analysis_plot.traces) == 1
    trace = window.analysis_plot.traces[0]
    assert trace.label == "Front left MMM"
    assert trace.frequency_hz == tuple(result.frequencies_hz)
    assert trace.valid_mask == tuple(result.valid_mask)
    assert "сегм." in window.analysis_quality_label.text()
    assert "клиппинг входа/опоры" in window.analysis_quality_label.text()
    window.close()


def test_adding_mmm_trace_preserves_existing_sweep_phase_and_impulse(application) -> None:
    from awavesq.application.use_cases.mmm import AnalyzeMmm
    from awavesq.domain.measurement import MmmSettings

    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    phase_trace = XYTrace(
        label="Sweep — фаза",
        x_values=(100.0, 1_000.0),
        y_values=(10.0, 20.0),
        valid_mask=(True, True),
    )
    impulse_trace = XYTrace(
        label="Sweep — IR",
        x_values=(0.0, 1.0),
        y_values=(0.0, 1.0),
        valid_mask=(True, True),
    )
    group_delay_trace = XYTrace(
        label="Sweep — групповая задержка",
        x_values=(100.0, 1_000.0),
        y_values=(0.4, 0.5),
        valid_mask=(True, True),
    )
    window.phase_plot.set_traces((phase_trace,))
    window.group_delay_plot.set_traces((group_delay_trace,))
    window.impulse_plot.set_traces((impulse_trace,))

    reference = np.random.default_rng(42).standard_normal(16_384)
    result = AnalyzeMmm().execute(
        0.5 * reference,
        reference,
        MmmSettings(segment_length_samples=4_096, hop_length_samples=2_048),
    )
    window.display_mmm_result(result, label="Front left MMM")

    assert window.phase_plot.traces == (phase_trace,)
    assert window.group_delay_plot.traces == (group_delay_trace,)
    assert window.impulse_plot.traces == (impulse_trace,)
    assert window.analysis_plot.traces[0].label == "Front left MMM"
    window.close()


def test_analysis_plot_preserves_mmm_invalid_frequency_gaps(application) -> None:
    from awavesq.application.use_cases.mmm import AnalyzeMmm
    from awavesq.domain.measurement import MmmSettings

    rng = np.random.default_rng(20261215)
    reference_block = rng.standard_normal(8_192)
    spectrum = np.fft.rfft(reference_block)
    frequencies = np.fft.rfftfreq(reference_block.size, 1.0 / 48_000)
    spectrum[frequencies > 2_000.0] = 0.0
    reference = np.tile(np.fft.irfft(spectrum, n=8_192), 12)
    result = AnalyzeMmm().execute(
        0.5 * reference,
        reference,
        MmmSettings(
            segment_length_samples=8_192,
            hop_length_samples=4_096,
        ),
    )
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    window.display_mmm_result(result)

    trace = window.analysis_plot.traces[0]
    assert any(not value for value in trace.valid_mask)
    assert any(value for value in trace.valid_mask)
    window.close()



def test_measurement_ui_resolves_calibration_for_selected_orientation(application, tmp_path) -> None:
    store = MicrophoneCalibrationStore(tmp_path / "calibrations.json")
    zero = tmp_path / "em01_0deg.txt"
    ninety = tmp_path / "em01_90deg.txt"
    zero.write_text("20 0\n100 0\n1000 0\n10000 0\n20000 0\n", encoding="utf-8")
    ninety.write_text("20 1\n100 1\n1000 1\n10000 1\n20000 1\n", encoding="utf-8")
    microphone = FakeUsbMicrophonePort().list_microphones()[0]
    store.register(microphone, "0deg", zero)
    store.register(microphone, "90deg", ninety)

    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        usb_microphone_port=FakeUsbMicrophonePort(),
        audio_output_port=FakeAudioOutputPort(),
        calibration_store=store,
    )
    window._refresh_audio_devices()
    assert window.calibration_status_label.text() == "Калибровка: назначена"
    assert "em01_0deg.txt" in window.microphone_calibration_detail_label.text()
    assert "SHA-256 проверен" in window.microphone_calibration_detail_label.text()

    window.calibration_orientation_combo.setCurrentIndex(1)
    assert window.calibration_status_label.text() == "Калибровка: назначена"
    assert "em01_90deg.txt" in window.microphone_calibration_detail_label.text()
    assert window._selected_calibration.assignment.orientation == "90deg"
    window.close()


def test_measurement_ui_does_not_enable_auto_calibration_without_serial(application, tmp_path) -> None:
    class NoSerialMicrophonePort:
        def list_microphones(self):
            device = FakeUsbMicrophonePort().list_microphones()[0]
            return (
                UsbMicrophoneDescriptor(
                    device_id=device.device_id,
                    name=device.name,
                    sample_rates_hz=device.sample_rates_hz,
                    input_channels=device.input_channels,
                    usb_transport_id=device.usb_transport_id,
                    manufacturer=device.manufacturer,
                    product=device.product,
                    vendor_id=device.vendor_id,
                    product_id=device.product_id,
                    serial_number=None,
                ),
            )

    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        usb_microphone_port=NoSerialMicrophonePort(),
        audio_output_port=FakeAudioOutputPort(),
        calibration_store=MicrophoneCalibrationStore(tmp_path / "calibrations.json"),
    )
    window._refresh_audio_devices()
    assert not window.select_calibration_button.isEnabled()
    assert "не назначен" in window.microphone_calibration_detail_label.text()
    window.close()



def test_measurement_ui_mmm_preflight_warns_when_calibration_is_missing(application) -> None:
    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        usb_microphone_port=FakeUsbMicrophonePort(),
        audio_output_port=FakeAudioOutputPort(),
    )
    window._refresh_audio_devices()
    window.measurement_mode_combo.setCurrentIndex(0)
    window.measurement_preflight_button.click()
    assert "Формат совместим, но есть предупреждения" in window.measurement_preflight_label.text()
    assert "calibration is not loaded" in window.measurement_preflight_label.text()
    assert "Потоки ещё не открыты" in window.measurement_preflight_label.text()
    assert window.measurement_preparation_panel.preparation.checks.format_compatibility_verified
    window.close()


def test_measurement_ui_sweep_preflight_rejects_mono_playback(application) -> None:
    class MonoOutputPort:
        def list_outputs(self):
            return (
                AudioOutputDescriptor(
                    device_id="mono",
                    name="Mono output",
                    sample_rates_hz=(48_000,),
                    output_channels=1,
                ),
            )

    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        usb_microphone_port=FakeUsbMicrophonePort(),
        audio_output_port=MonoOutputPort(),
    )
    window._refresh_audio_devices()
    window.measurement_mode_combo.setCurrentIndex(1)
    window.measurement_preflight_button.click()
    assert "Формат несовместим" in window.measurement_preflight_label.text()
    assert "requires stereo playback" in window.measurement_preflight_label.text()
    assert not window.measurement_preparation_panel.preparation.checks.format_compatibility_verified
    window.close()



def test_measurement_mode_selector_switches_dedicated_preparation_page_and_resets(application):
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())

    panel = window.measurement_preparation_panel
    panel.physical_confirmation.setChecked(True)
    assert panel.preparation.checks.mmm_movement_procedure_confirmed

    window.measurement_mode_combo.setCurrentIndex(1)
    assert panel.mode.value == "sweep"
    assert panel.pages.currentIndex() == 1
    assert not panel.physical_confirmation.isChecked()
    assert "фиксированной точке" in panel.heading.text()

    window.measurement_mode_combo.setCurrentIndex(0)
    assert panel.mode.value == "mmm"
    assert panel.pages.currentIndex() == 0
    assert not panel.physical_confirmation.isChecked()
    window.close()



def test_measurement_workspace_exposes_real_acoustic_preflight_action(application) -> None:
    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        usb_microphone_port=FakeUsbMicrophonePort(),
        audio_output_port=FakeAudioOutputPort(),
    )

    assert window.run_acoustic_preflight_button.text() == "Автонастройка уровней и проверка тракта"
    assert window.run_acoustic_preflight_button.isEnabled()
    assert not window.measurement_preparation_panel.routing_confirmation.isEnabled()
    assert not window.measurement_preparation_panel.preparation.checks.ambient_noise_preflight_passed

    window.close()


def test_application_theme_uses_a_font_with_cyrillic_glyphs(application):
    from PySide6.QtGui import QFont, QRawFont

    from awavesq.ui.theme import resolve_ui_font_family

    family = resolve_ui_font_family()
    raw_font = QRawFont.fromFont(QFont(family))
    assert raw_font.isValid()
    assert all(raw_font.supportsCharacter(ord(character)) for character in "АяЁё№")

def test_acquired_capture_is_added_to_project_and_persisted(application, tmp_path) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    samples = np.linspace(-0.2, 0.2, 4096, dtype=np.float32)

    measurement_id = window._register_acquired_measurement(
        name="MMM — исходная запись",
        kind="mmm",
        sample_rate_hz=48_000,
        samples=samples,
        microphone_device_id="usb-mic-001",
        output_device_id="wasapi-out-002",
        microphone_channel=0,
        output_channel=1,
        calibration_file_sha256="a" * 64,
        orientation_degrees=90,
        analog_gain_db=None,
        capture_block_count=4,
        first_adc_frame_index=128,
        stimulus_sha256="b" * 64,
    )

    assert window.active_project is not None
    record = window.active_project.measurements[0]
    assert record.measurement_id == measurement_id
    assert record.sample_count == samples.size
    assert record.microphone_device_id == "usb-mic-001"
    assert record.output_device_id == "wasapi-out-002"
    assert record.microphone_channel == 0
    assert record.output_channel == 1
    assert record.calibration_file_sha256 == "a" * 64
    assert record.orientation_degrees == 90
    assert record.analog_gain_db is None
    assert record.capture_block_count == 4
    assert record.first_adc_frame_index == 128
    assert record.stimulus_sha256 == "b" * 64
    assert window._dirty is True
    assert np.array_equal(window._measurement_arrays[measurement_id], samples)

    path = tmp_path / "captured.awavesq"
    assert window._save_to_path(path) is True

    reopened = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    assert reopened._open_from_path(path) is True
    assert reopened.active_project is not None
    restored = reopened.active_project.measurements[0]
    assert restored.kind == "mmm"
    assert restored.microphone_device_id == "usb-mic-001"
    assert restored.output_device_id == "wasapi-out-002"
    assert restored.calibration_file_sha256 == "a" * 64
    assert restored.orientation_degrees == 90
    assert restored.first_adc_frame_index == 128
    assert np.array_equal(reopened._measurement_arrays[measurement_id], samples)

    window.close()
    reopened.close()


def test_sweep_capture_persists_timing_reference_identity(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    measurement_id = window._register_acquired_measurement(
        name="Sweep — исходная запись",
        kind="sweep",
        sample_rate_hz=48_000,
        samples=np.zeros(2048, dtype=np.float32),
        timing_reference_id="usb-output:stereo-marker",
        timing_session_id="session-001",
    )

    record = window.active_project.measurements[0]
    assert record.measurement_id == measurement_id
    assert record.timing_reference_id == "usb-output:stereo-marker"
    assert record.timing_session_id == "session-001"
    window.close()



def test_analysis_workspace_prioritizes_graph_area_and_compact_controls(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    window.navigation.setCurrentRow(2)

    assert window.pages.currentIndex() == 2
    assert window.inspector_dock.isHidden()
    assert window.audio_status_label.isHidden()
    assert window.calibration_status_label.isHidden()
    assert window.dsp_status_label.isHidden()
    assert window.analysis_tabs.count() == 4
    assert window.analysis_tabs.tabText(0) == "АЧХ"
    assert window.analysis_tabs.tabText(1) == "Фаза"
    assert window.analysis_tabs.tabText(2) == "Групповая задержка"
    assert window.analysis_tabs.tabText(3) == "Импульсная"
    assert window.analysis_autoscale_button.text() == "Автомасштаб dB"
    assert window.analysis_autoscale_button.isEnabled()
    assert window.analysis_reset_button.text() == "Сброс масштаба"
    assert window.minimumWidth() <= 900

    window.navigation.setCurrentRow(0)
    assert not window.inspector_dock.isHidden()
    assert not window.audio_status_label.isHidden()
    window.close()


def test_sweep_analysis_is_rendered_in_analysis_workspace(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    markers = TimingMarkers(
        first_sample=100,
        second_sample=1_100,
        expected_separation_samples=1_000,
        observed_separation_samples=1_000,
        drift_ppm=0.0,
        correlation_first=0.99,
        correlation_second=0.98,
    )
    result = SweepAnalysis(
        frequencies_hz=np.array([100.0, 1_000.0, 10_000.0]),
        magnitude_db=np.array([-2.0, 0.0, -3.0]),
        phase_rad=np.array([0.1, 0.2, 0.3]),
        group_delay_ms=np.zeros(3),
        impulse_response=np.array([0.0, 1.0, 0.0]),
        impulse_time_seconds=np.array([0.0, 1 / 48_000, 2 / 48_000]),
        arrival_delay_ms=2.5,
        clock_drift_ppm=0.0,
        timing_markers=markers,
        arrival_onset_confidence_db=18.0,
        phase_valid_mask=np.array([True, True, False]),
        magnitude_valid_mask=np.array([True, True, True]),
    )

    window.display_sweep_result(result)

    assert len(window.analysis_plot.traces) == 1
    assert window.analysis_plot.traces[0].label == "Sweep"
    assert len(window.phase_plot.traces) == 1
    assert window.phase_plot.traces[0].label == "Sweep — фаза"
    assert len(window.group_delay_plot.traces) == 1
    assert window.group_delay_plot.traces[0].label == "Sweep — групповая задержка"
    assert window.group_delay_plot.traces[0].valid_mask == (True, False, False)
    assert window.phase_plot.traces[0].valid_mask == (True, True, False)
    np.testing.assert_allclose(
        window.phase_plot.traces[0].y_values[:2], np.degrees(np.array([0.1, 0.2]))
    )
    assert len(window.impulse_plot.traces) == 1
    assert window.impulse_plot.traces[0].label == "Sweep — IR"
    assert "валидные точки АЧХ 3/3" in window.analysis_quality_label.text()
    assert "задержка прихода 2.500 ms" in window.analysis_quality_label.text()

    window.display_sweep_result(result)
    assert tuple(trace.label for trace in window.analysis_plot.traces) == ("Sweep", "Sweep (2)")
    assert tuple(trace.label for trace in window.phase_plot.traces) == (
        "Sweep — фаза", "Sweep (2) — фаза"
    )
    window.close()




def test_phase_plot_mask_preserves_unwrapped_phase_without_mutating_source_mask() -> None:
    phase = np.array([179.0, 181.0, 190.0, 200.0])
    source_mask = np.array([True, True, True, False])

    result = _phase_plot_valid_mask(phase, source_mask)

    assert result.tolist() == [True, True, True, False]
    assert source_mask.tolist() == [True, True, True, False]


def test_sweep_unwrapped_phase_is_preserved_and_autoscaled(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    markers = TimingMarkers(
        first_sample=100,
        second_sample=1_100,
        expected_separation_samples=1_000,
        observed_separation_samples=1_000,
        drift_ppm=0.0,
        correlation_first=0.99,
        correlation_second=0.98,
    )
    phase_degrees = np.array([179.0, 181.0, 190.0])
    result = SweepAnalysis(
        frequencies_hz=np.array([100.0, 1_000.0, 10_000.0]),
        magnitude_db=np.array([-2.0, 0.0, -3.0]),
        phase_rad=np.radians(phase_degrees),
        group_delay_ms=np.zeros(3),
        impulse_response=np.array([0.0, 1.0, 0.0]),
        impulse_time_seconds=np.array([0.0, 1 / 48_000, 2 / 48_000]),
        arrival_delay_ms=2.5,
        clock_drift_ppm=0.0,
        timing_markers=markers,
        arrival_onset_confidence_db=18.0,
        phase_valid_mask=np.array([True, True, True]),
        magnitude_valid_mask=np.array([True, True, True]),
    )

    window.display_sweep_result(result)

    trace = window.phase_plot.traces[0]
    assert trace.valid_mask == (True, True, True)
    np.testing.assert_allclose(trace.y_values, phase_degrees)
    assert window.phase_plot.y_range[0] < 179.0
    assert window.phase_plot.y_range[1] > 190.0
    window.close()


def test_invalid_new_sweep_impulse_does_not_clear_previous_trace(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    previous = XYTrace(
        label="Previous Sweep — IR",
        x_values=(0.0, 1.0),
        y_values=(0.0, 1.0),
        valid_mask=(True, True),
    )
    window.impulse_plot.set_traces((previous,))
    markers = TimingMarkers(
        first_sample=100,
        second_sample=1_100,
        expected_separation_samples=1_000,
        observed_separation_samples=1_000,
        drift_ppm=0.0,
        correlation_first=0.99,
        correlation_second=0.98,
    )
    result = SweepAnalysis(
        frequencies_hz=np.array([100.0, 1_000.0, 10_000.0]),
        magnitude_db=np.array([-2.0, 0.0, -3.0]),
        phase_rad=np.array([0.1, 0.2, 0.3]),
        group_delay_ms=np.array([0.4, 0.5, 0.6]),
        impulse_response=np.array([1.0]),
        impulse_time_seconds=np.array([0.0]),
        arrival_delay_ms=2.5,
        clock_drift_ppm=0.0,
        timing_markers=markers,
        arrival_onset_confidence_db=18.0,
        phase_valid_mask=np.array([True, True, True]),
        magnitude_valid_mask=np.array([True, True, True]),
    )

    window.display_sweep_result(result)

    assert window.impulse_plot.traces == (previous,)
    window.close()


def test_sweep_display_handles_all_impulse_traces_hidden(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    hidden_impulse = XYTrace(
        label="Sweep — IR",
        x_values=(0.0, 1.0),
        y_values=(0.0, 1.0),
        valid_mask=(True, True),
    )
    window.impulse_plot.set_traces((hidden_impulse,))
    assert window.impulse_plot.set_trace_visible("Sweep — IR", False)

    markers = TimingMarkers(
        first_sample=100,
        second_sample=1_100,
        expected_separation_samples=1_000,
        observed_separation_samples=1_000,
        drift_ppm=0.0,
        correlation_first=0.99,
        correlation_second=0.98,
    )
    result = SweepAnalysis(
        frequencies_hz=np.array([100.0, 1_000.0, 10_000.0]),
        magnitude_db=np.array([-2.0, 0.0, -3.0]),
        phase_rad=np.array([0.1, 0.2, 0.3]),
        group_delay_ms=np.array([0.4, 0.5, 0.6]),
        impulse_response=np.array([0.0, 1.0, 0.0]),
        impulse_time_seconds=np.array([0.0, 1 / 48_000, 2 / 48_000]),
        arrival_delay_ms=2.5,
        clock_drift_ppm=0.0,
        timing_markers=markers,
        arrival_onset_confidence_db=18.0,
        phase_valid_mask=np.array([True, True, True]),
        magnitude_valid_mask=np.array([True, True, True]),
    )

    window.display_sweep_result(result)

    assert window.impulse_plot.traces
    assert window.impulse_plot.visible_traces == ()
    window.close()


def test_sweep_analysis_dataset_is_saved_and_restored(application, tmp_path) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    source_id = window._register_acquired_measurement(
        name="Sweep source",
        kind="sweep",
        sample_rate_hz=48_000,
        samples=np.zeros(128),
        timing_reference_id="right-cdt",
        timing_session_id="session-restore",
    )
    markers = TimingMarkers(
        first_sample=100,
        second_sample=1_100,
        expected_separation_samples=1_000,
        observed_separation_samples=1_000,
        drift_ppm=0.0,
        correlation_first=0.99,
        correlation_second=0.98,
    )
    result = SweepAnalysis(
        frequencies_hz=np.array([100.0, 1_000.0, 10_000.0]),
        magnitude_db=np.array([-2.0, 0.0, -3.0]),
        phase_rad=np.array([0.1, 0.2, 0.3]),
        group_delay_ms=np.array([0.4, 0.5, 0.6]),
        impulse_response=np.array([0.0, 1.0, 0.0]),
        impulse_time_seconds=np.array([0.0, 1 / 48_000, 2 / 48_000]),
        arrival_delay_ms=2.5,
        clock_drift_ppm=3.0,
        timing_markers=markers,
        timing_reference_id="right-cdt",
        timing_session_id="session-restore",
        arrival_onset_confidence_db=18.0,
        phase_valid_mask=np.array([True, True, False]),
        magnitude_valid_mask=np.array([True, True, True]),
    )
    analysis_id = window._persist_sweep_analysis(source_id, 48_000, result)
    second_analysis_id = window._persist_sweep_analysis(source_id, 48_000, result)
    assert second_analysis_id != analysis_id
    # Simulate an older archive whose stored group-delay mask only tracked
    # finite values and did not exclude phase-invalid derivative stencils.
    legacy_analysis = window._measurement_arrays[analysis_id].copy()
    legacy_analysis[:, 6] = 1.0
    window._measurement_arrays[analysis_id] = legacy_analysis
    impulse_id = window._register_acquired_measurement(
        name="Sweep IR time series",
        kind="impulse",
        sample_rate_hz=48_000,
        samples=np.column_stack((result.impulse_time_seconds, result.impulse_response)),
        source_measurement_id=source_id,
        data_role="sweep_impulse",
        timing_reference_id=result.timing_reference_id,
        timing_session_id=result.timing_session_id,
        analysis_metadata={"format": "awavesq.sweep-impulse.v1", "arrival_delay_ms": 2.5},
    )
    stored = window._measurement_arrays[analysis_id]
    assert stored.shape == (3, 7)
    np.testing.assert_array_equal(stored[:, 2], result.phase_rad)
    np.testing.assert_array_equal(stored[:, 3], result.group_delay_ms)

    path = tmp_path / "sweep-analysis.awavesq"
    assert window._save_to_path(path)
    reopened = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    assert reopened._open_from_path(path)
    assert len(reopened.analysis_plot.traces) == 2
    assert len(reopened.phase_plot.traces) == 2
    assert reopened.phase_plot.traces[0].valid_mask == (True, True, False)
    assert len(reopened.group_delay_plot.traces) == 2
    assert reopened.group_delay_plot.traces[0].valid_mask == (True, False, False)
    assert len(reopened.impulse_plot.traces) == 1
    np.testing.assert_array_equal(reopened.impulse_plot.traces[0].x_values, result.impulse_time_seconds * 1000.0)
    np.testing.assert_array_equal(reopened.impulse_plot.traces[0].y_values, result.impulse_response)
    trace = reopened.analysis_plot.traces[0]
    assert trace.label == "Sweep — АЧХ, фаза и групповая задержка"
    assert reopened.analysis_plot.traces[1].label == "Sweep — АЧХ, фаза и групповая задержка (2)"
    assert reopened.phase_plot.traces[1].label.endswith("(2) — фаза")
    assert reopened.group_delay_plot.traces[1].label.endswith("(2) — групповая задержка")
    np.testing.assert_array_equal(trace.frequency_hz, result.frequencies_hz)
    np.testing.assert_array_equal(trace.level_db, result.magnitude_db)
    restored_record = next(item for item in reopened.active_project.measurements if item.measurement_id == analysis_id)
    assert restored_record.source_measurement_id == source_id
    assert restored_record.data_role == "sweep_analysis"
    restored_ir = next(item for item in reopened.active_project.measurements if item.measurement_id == impulse_id)
    assert restored_ir.data_role == "sweep_impulse"
    np.testing.assert_array_equal(reopened._measurement_arrays[impulse_id][:, 0], result.impulse_time_seconds)
    np.testing.assert_array_equal(reopened._measurement_arrays[impulse_id][:, 1], result.impulse_response)
    assert "дрейф 3.0 ppm" in reopened.analysis_quality_label.text()
    assert "IR из проекта" in reopened.analysis_quality_label.text()
    window.close()
    reopened.close()



def test_mmm_analysis_dataset_is_saved_and_restored(application, tmp_path) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    source_id = window._register_acquired_measurement(
        name="MMM source",
        kind="mmm",
        sample_rate_hz=48_000,
        samples=np.zeros(256),
    )
    result = MmmAnalysisResult(
        frequencies_hz=np.array([100.0, 1_000.0, 10_000.0]),
        valid_mask=np.array([True, True, False]),
        resolution_confidence=np.array([1.0, 0.9, 0.5]),
        raw_response_db=np.array([1.0, 0.0, np.nan]),
        normalized_response_db=np.array([0.5, -0.5, np.nan]),
        segments_averaged=20,
        effective_averages=18.0,
        normalization_band_hz=(500.0, 1_000.0),
        temporal_coherence=np.array([0.9, 0.8, np.nan]),
        coherence_valid_mask=np.array([True, True, False]),
        input_clipped_fraction=0.0,
        reference_clipped_fraction=0.0,
        quality_fft_bin_spacing_hz=2.93,
        response_fft_bin_spacing_hz=0.73,
        resolution_limited_below_hz=40.0,
    )
    from awavesq.application.use_cases.noise_preflight import NoisePreflightResult
    from awavesq.core.noise import NoiseMarginResult

    noise_analysis = NoiseMarginResult(
        center_frequencies_hz=np.array([100.0, 1_000.0]),
        background_power=np.array([1e-8, 1e-8]),
        active_power=np.array([1e-5, 1e-5]),
        estimated_signal_power=np.array([1e-5 - 1e-8, 1e-5 - 1e-8]),
        margin_db=np.array([30.0, 31.0]),
        valid_mask=np.array([True, True]),
        passed_mask=np.array([True, True]),
        recommended_margin_db=30.0,
    )
    noise_preflight = NoisePreflightResult(
        analysis=noise_analysis,
        passed=True,
        required_margin_db=30.0,
        working_band_hz=(20.0, 20_000.0),
        valid_band_count=2,
        total_band_count=2,
        failed_center_frequencies_hz=(),
    )
    speaker_id = "2f2f7d8b-6e9a-4c8f-a12b-3f0b2f6d1a90"
    analysis_id = window._persist_mmm_analysis(
        source_id,
        48_000,
        result,
        noise_preflight_result=noise_preflight,
        speaker_id=speaker_id,
        speaker_class="midbass",
        speaker_name="Left midbass",
    )
    stored = window._measurement_arrays[analysis_id]
    assert stored.shape == (3, 7)
    assert stored[2, 3] == 0.0
    assert stored[2, 5] == 0.0
    path = tmp_path / "mmm-analysis.awavesq"
    assert window._save_to_path(path)
    reopened = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    assert reopened._open_from_path(path)
    assert len(reopened.analysis_plot.traces) == 1
    trace = reopened.analysis_plot.traces[0]
    assert trace.label == "MMM — рассчитанная АЧХ и качество"
    np.testing.assert_array_equal(trace.frequency_hz, result.frequencies_hz)
    np.testing.assert_array_equal(trace.level_db, np.nan_to_num(result.normalized_response_db))
    assert tuple(trace.valid_mask) == (True, True, False)
    assert "MMM из проекта" in reopened.analysis_quality_label.text()
    analysis_record = next(
        item for item in reopened.active_project.measurements
        if item.measurement_id == analysis_id
    )
    metadata = json.loads(analysis_record.analysis_metadata_json)
    assert metadata["noise_preflight"]["passed"] is True
    assert metadata["noise_preflight"]["required_margin_db"] == 30.0
    assert metadata["noise_preflight"]["valid_band_count"] == 2
    assert metadata["noise_preflight"]["passed_mask"] == [True, True]
    assert metadata["speaker_id"] == speaker_id
    assert metadata["speaker_class"] == "midbass"
    assert metadata["speaker_name"] == "Left midbass"
    window.close()
    reopened.close()



def test_system_configuration_dialog_builds_vehicle_topology_and_target(application, monkeypatch):
    def reject_unexpected_warning(_parent, title, message):
        raise AssertionError(f"Unexpected dialog warning: {title}: {message}")

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(reject_unexpected_warning))
    dialog = SystemConfigurationDialog()
    dialog._loaded_target_curve = ProjectTargetCurve(
        target_curve_id="f3a5a58b-5bb6-4b6d-b49a-9b48b2d8e09f",
        name="target_from_txt",
        frequencies_hz=(20.0, 100.0, 1000.0, 10000.0, 20000.0),
        levels_db=(12.0, 5.0, 0.0, 1.0, 2.0),
    )
    dialog.rows[-1].enabled.setChecked(True)
    dialog.rows[-1].channel2_enabled.setChecked(True)
    dialog._accept()

    configuration = dialog.configuration
    assert configuration is not None
    assert configuration.dsp_channel_count == 8
    assert len(configuration.speakers) == 5
    assert configuration.used_dsp_channels == (1, 2, 3, 4, 7, 8)
    assert configuration.free_dsp_channels == (5, 6)
    assert dialog.target_curve is not None
    assert dialog.target_curve.frequencies_hz == (20.0, 100.0, 1000.0, 10000.0, 20000.0)
    dialog.close()


def test_2d_vehicle_map_selects_speaker_zones_and_supports_zoom(application):
    dialog = SystemConfigurationDialog()
    dialog.resize(1360, 900)
    dialog.show()
    application.processEvents()

    dialog._select_vehicle_slot("front_door_left")
    assert dialog._table.currentRow() == 2
    assert dialog.vehicle._selected_speaker_id == "front_door_left"

    initial_zoom = dialog.vehicle._zoom
    dialog.vehicle.zoom_by(1.1)
    assert dialog.vehicle._zoom > initial_zoom
    dialog.vehicle.reset_view()
    assert dialog.vehicle._zoom == 1.0

    image = dialog.vehicle.grab().toImage()
    assert not image.isNull()
    assert image.width() >= 420
    assert len({image.pixel(x, y) for x in range(0, image.width(), 13)
                for y in range(0, image.height(), 13)}) > 30

    # A click on a mapped marker emits its stable speaker slot identifier.
    scale, offset_x, offset_y = dialog.vehicle._scene_transform()
    marker_x = int(offset_x + 0.225 * 600 * scale)
    marker_y = int(offset_y + 0.405 * 820 * scale)
    spy = QSignalSpy(dialog.vehicle.speaker_selected)
    QTest.mouseClick(dialog.vehicle, Qt.MouseButton.LeftButton, pos=QPoint(marker_x, marker_y))
    assert spy.count() == 1
    assert spy.at(0)[0] == "front_door_left"
    dialog.close()


def test_system_configuration_dialog_imports_valid_txt_target_curve(application, tmp_path, monkeypatch):
    path = tmp_path / "Velvet_Abyss.txt"
    path.write_text(
        "# Frequency_Hz Level_dB\n20 17\n40 12\n100 5\n1000 0\n20000 2\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(path), "Text files (*.txt)")),
    )
    dialog = SystemConfigurationDialog()
    dialog._browse_target_curve()

    assert dialog._loaded_target_curve is not None
    assert dialog._loaded_target_curve.name == "Velvet_Abyss"
    assert dialog._loaded_target_curve.frequencies_hz == (20.0, 40.0, 100.0, 1000.0, 20000.0)
    assert dialog._loaded_target_curve.levels_db == (17.0, 12.0, 5.0, 0.0, 2.0)
    assert "Проверка пройдена" in dialog.target_curve_status.text()
    dialog.close()


def test_system_configuration_dialog_rejects_invalid_txt_target_curve(application, tmp_path, monkeypatch):
    path = tmp_path / "invalid.txt"
    path.write_text("20 0\n100 1\n80 2\n", encoding="utf-8")
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(path), "Text files (*.txt)")),
    )
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *args, **kwargs: None))
    dialog = SystemConfigurationDialog()
    dialog._browse_target_curve()

    assert dialog._loaded_target_curve is None
    assert "строго возрастать" in dialog.target_curve_status.text()
    dialog.close()


def test_system_configuration_dialog_keeps_acoustic_hpf_and_lpf_independent(application):
    dialog = SystemConfigurationDialog()
    left_midbass = dialog.rows[2]
    left_midbass.hpf_enabled.setChecked(True)
    left_midbass.hpf.setValue(70.0)
    left_midbass.lpf_enabled.setChecked(False)
    speaker = left_midbass.build()

    assert speaker is not None
    assert speaker.acoustic_hpf is not None
    assert speaker.acoustic_hpf.frequency_hz == 70.0
    assert speaker.acoustic_lpf is None
    dialog.close()


def test_measurement_page_exposes_disabled_cancel_control_when_idle(application) -> None:
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    assert window.cancel_measurement_button.text() == "Отменить измерение"
    assert window.cancel_measurement_button.objectName() == "cancelMeasurementButton"
    assert not window.cancel_measurement_button.isEnabled()
    window.close()


def test_measurement_cancel_button_requests_worker_cancellation(application) -> None:
    class FakeTask:
        is_running = True

        def __init__(self):
            self.cancel_called = False

        def cancel(self):
            self.cancel_called = True

    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    task = FakeTask()
    window._measurement_task = task
    window.cancel_measurement_button.setEnabled(True)

    window._cancel_measurement_run()

    assert task.cancel_called
    assert not window.cancel_measurement_button.isEnabled()
    assert "Запрошена отмена" in window.measurement_preflight_label.text()
    window._measurement_task = None
    window.close()
