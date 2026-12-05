from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from awavesq.domain.system_configuration import SpeakerPosition, SpeakerSide, SpeakerType
from awavesq.ui.main_window import SpeakerEditorDialog, SpeakerRow


@pytest.fixture
def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_speaker_editor_contains_routing_and_acoustic_controls(application):
    row = SpeakerRow(
        SpeakerPosition.FRONT_DOOR,
        SpeakerSide.LEFT,
        "Передняя дверь левая",
        (SpeakerType.MIDBASS, SpeakerType.COAXIAL),
        SpeakerType.MIDBASS,
        3,
    )
    editor = SpeakerEditorDialog(row, 8, {2, 4})

    assert editor.channel1.currentData() == 3
    assert editor.channel1.model().item(editor.channel1.findData(2)).isEnabled() is False
    assert editor.channel1.model().item(editor.channel1.findData(4)).isEnabled() is False
    assert editor.hpf is not None
    assert editor.lpf is not None
    assert editor.hpf_alignment.count() == row.hpf_alignment.count()
    assert editor.lpf_slope.count() == row.lpf_slope.count()

    editor.channel1.setCurrentIndex(editor.channel1.findData(5))
    editor.hpf_enabled.setChecked(True)
    editor.hpf.setValue(400.0)
    editor.apply_to_row()

    assert row.channel1.value() == 5
    assert row.hpf_enabled.isChecked()
    assert row.hpf.value() == 400.0
    editor.close()


def test_subwoofer_editor_exposes_second_dsp_channel(application):
    row = SpeakerRow(
        SpeakerPosition.TRUNK,
        SpeakerSide.CENTER,
        "subwoofer",
        (SpeakerType.SUBWOOFER,),
        SpeakerType.SUBWOOFER,
        7,
    )
    editor = SpeakerEditorDialog(row, 8, {1, 2})

    assert editor.channel2_enabled.isVisible() is False or editor.channel2_enabled.isChecked() is False
    editor.enabled.setChecked(True)
    editor.channel2_enabled.setChecked(True)
    editor._sync()

    assert editor.channel2.isEnabled()
    editor.channel2.setCurrentIndex(editor.channel2.findData(8))
    editor.apply_to_row()

    assert row.channel2_enabled.isChecked()
    assert row.channel2.value() == 8
    editor.close()
