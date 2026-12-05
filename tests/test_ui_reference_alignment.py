from __future__ import annotations

import os
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QSettings
from PySide6.QtTest import QTest

from awavesq.application.ports.audio import AudioOutputDescriptor, UsbMicrophoneDescriptor
from awavesq.core.sweep import SweepAnalysis, TimingMarkers
from awavesq.ui import reference_alignment_app as alignment_ui
from awavesq.ui.reference_alignment_app import (
    AlignmentSpeaker,
    ReferenceAlignmentWindow,
    _SpeakerDialog,
)


class _FakeAudioBackend:
    def list_microphones(self):
        return (
            UsbMicrophoneDescriptor(
                device_id="usb:em01",
                name="Eversolo EM-01",
                sample_rates_hz=(48_000,),
                input_channels=1,
                usb_transport_id="USB\\VID_1234&PID_5678\\EM01",
                vendor_id=0x1234,
                product_id=0x5678,
                serial_number="EM01",
                exclusive_mode_supported=True,
            ),
        )

    def list_outputs(self):
        return (
            AudioOutputDescriptor(
                device_id="wasapi:headphones",
                name="Headphones / AUX",
                sample_rates_hz=(48_000,),
                output_channels=2,
                host_api="Windows WASAPI",
            ),
        )


@pytest.fixture
def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    settings = QSettings("AwaveSQ", "AwaveAlign")
    settings.clear()
    settings.sync()
    return app


def _wait_for_idle(application, window) -> None:
    deadline = time.monotonic() + 5.0
    while window._busy and time.monotonic() < deadline:
        application.processEvents()
        QTest.qWait(20)
    application.processEvents()
    assert not window._busy


def test_alignment_window_has_dedicated_reference_first_workflow(application) -> None:
    backend = _FakeAudioBackend()
    window = ReferenceAlignmentWindow(backend, backend)
    _wait_for_idle(application, window)

    assert window.windowTitle().startswith("Awave Align")
    assert "AUX R" in window.route_banner.text()
    assert "AUX L" in window.route_banner.text()
    assert window.microphone_combo.currentData() == "usb:em01"
    assert window.output_combo.currentData() == "wasapi:headphones"
    assert window.measure_reference_button.text().startswith("1")
    assert window.measure_speaker_button.text().startswith("2")
    assert window.speaker_table.columnCount() == 7
    assert window.results_table.columnCount() == 7
    window.close()


def test_speaker_dialog_keeps_timing_reference_separate_from_phase_reference(application) -> None:
    dialog = _SpeakerDialog(
        (
            ("right_cdt", "Правый CDT · временная опора"),
            ("midbass", "Левый мидбас"),
        )
    )
    dialog.name.setText("Сабвуфер")
    dialog.low.setValue(30.0)
    dialog.high.setValue(80.0)
    dialog.parent_combo.setCurrentIndex(1)
    speaker = dialog.value("subwoofer")

    assert speaker.name == "Сабвуфер"
    assert speaker.phase_reference_id == "midbass"
    assert speaker.low_hz == 30.0
    assert speaker.high_hz == 80.0


def test_phase_plot_uses_only_positive_frequency_bins(application) -> None:
    backend = _FakeAudioBackend()
    window = ReferenceAlignmentWindow(backend, backend)
    _wait_for_idle(application, window)
    frequencies = np.linspace(0.0, 20_000.0, 2_049)
    phase = -2.0 * np.pi * frequencies * 0.001
    analysis = SweepAnalysis(
        frequencies_hz=frequencies,
        magnitude_db=np.zeros(frequencies.size),
        phase_rad=phase,
        group_delay_ms=np.ones(frequencies.size),
        impulse_response=np.zeros(64),
        impulse_time_seconds=np.arange(64) / 48_000.0,
        arrival_delay_ms=1.0,
        clock_drift_ppm=0.0,
        timing_markers=TimingMarkers(0, 48_000, 48_000, 48_000, 0.0, 1.0, 1.0),
        timing_reference_id="right_cdt",
        timing_session_id="session-1",
        phase_valid_mask=np.ones(frequencies.size, dtype=bool),
    )
    window._speakers = [
        AlignmentSpeaker("midbass", "Мидбас", 70.0, 400.0, "right_cdt")
    ]
    window._analyses = {"right_cdt": analysis, "midbass": analysis}
    window.speaker_table.setRowCount(1)
    window.speaker_table.selectRow(0)
    window._update_phase_plot()

    assert len(window.phase_plot.traces) == 2
    assert all(trace.x_values[0] >= 20.0 for trace in window.phase_plot.traces)
    window.close()


def test_uni_s_preset_builds_connected_phase_reference_chain(application) -> None:
    backend = _FakeAudioBackend()
    window = ReferenceAlignmentWindow(backend, backend)
    _wait_for_idle(application, window)

    window._load_uni_s_preset()

    by_name = {speaker.name: speaker for speaker in window._speakers}
    assert len(by_name) == 4
    left_cdt = by_name["CDT ES-02A · левый"]
    left_r6 = by_name["Best Balance R6 · левый"]
    right_r6 = by_name["Best Balance R6 · правый"]
    subwoofer = by_name["Recoil PW10D2 · сабвуфер"]
    assert left_cdt.phase_reference_id == "right_cdt"
    assert left_r6.phase_reference_id == left_cdt.speaker_id
    assert right_r6.phase_reference_id == "right_cdt"
    assert subwoofer.phase_reference_id == left_r6.speaker_id
    assert (subwoofer.low_hz, subwoofer.high_hz) == (60.0, 85.0)
    window.close()



def test_speaker_profile_is_restored_on_next_launch(application) -> None:
    backend = _FakeAudioBackend()
    first = ReferenceAlignmentWindow(backend, backend)
    _wait_for_idle(application, first)
    first._load_uni_s_preset()
    first.close()

    second = ReferenceAlignmentWindow(backend, backend)
    _wait_for_idle(application, second)

    assert len(second._speakers) == 4
    assert second._speakers[0].name == "CDT ES-02A · левый"
    assert second._speakers[3].name == "Recoil PW10D2 · сабвуфер"
    second.close()



def test_capture_uses_right_channel_for_reference_and_left_for_target(application, monkeypatch) -> None:
    backend = _FakeAudioBackend()
    window = ReferenceAlignmentWindow(backend, backend)
    _wait_for_idle(application, window)
    settings_seen = []
    timing_seen = []

    class FakeSession:
        def close(self):
            return None

    class FakeOpenSession:
        def __init__(self, *_args):
            pass

        def execute(self, **_kwargs):
            return FakeSession()

    class FakeCreateStimulus:
        def execute(self, settings):
            settings_seen.append(settings)
            return object()

    class FakeRunAcquisition:
        def execute(self, *_args, **_kwargs):
            return SimpleNamespace(capture_level_metrics=SimpleNamespace(peak_dbfs=-18.0))

    class FakeAnalyzeAcquisition:
        def execute(self, _acquisition, _stimulus, **kwargs):
            timing_seen.append(kwargs)
            frequencies = np.linspace(20.0, 8_000.0, 128)
            return SweepAnalysis(
                frequencies_hz=frequencies,
                magnitude_db=np.zeros(frequencies.size),
                phase_rad=np.zeros(frequencies.size),
                group_delay_ms=np.zeros(frequencies.size),
                impulse_response=np.zeros(64),
                impulse_time_seconds=np.arange(64) / 48_000.0,
                arrival_delay_ms=1.0,
                clock_drift_ppm=0.0,
                timing_markers=TimingMarkers(0, 48_000, 48_000, 48_000, 0.0, 1.0, 1.0),
                timing_reference_id=kwargs["timing_reference_id"],
                timing_session_id=kwargs["timing_session_id"],
                arrival_onset_confidence_db=12.0,
                phase_valid_mask=np.ones(frequencies.size, dtype=bool),
            )

    monkeypatch.setattr(alignment_ui, "OpenMeasurementAudioSession", FakeOpenSession)
    monkeypatch.setattr(alignment_ui, "CreateSweepStimulus", FakeCreateStimulus)
    monkeypatch.setattr(alignment_ui, "RunSweepAcquisition", FakeRunAcquisition)
    monkeypatch.setattr(alignment_ui, "AnalyzeAcquiredSweep", FakeAnalyzeAcquisition)

    window._capture("right_cdt", output_channel=1, speaker_name="Правый CDT")
    _wait_for_idle(application, window)
    window._capture("left_test", output_channel=0, speaker_name="Тестовый динамик")
    _wait_for_idle(application, window)

    assert [item.sweep_channel for item in settings_seen] == [1, 0]
    assert [item["timing_reference_id"] for item in timing_seen] == ["right_cdt", "right_cdt"]
    assert timing_seen[0]["timing_session_id"] == timing_seen[1]["timing_session_id"]
    assert window._analyses.keys() == {"right_cdt", "left_test"}
    window.close()
