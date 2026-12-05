from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication

from awavesq.ui.vehicle_2d_view import Vehicle2DView


_APP = None


@pytest.fixture
def application():
    global _APP
    _APP = QApplication.instance() or QApplication([])
    return _APP


def _anchors():
    return (
        ("front_pillar_left", (0.285, 0.245)),
        ("front_pillar_right", (0.715, 0.245)),
        ("front_door_left", (0.225, 0.405)),
        ("front_door_right", (0.775, 0.405)),
        ("rear_door_left", (0.225, 0.585)),
        ("rear_door_right", (0.775, 0.585)),
        ("trunk_subwoofer", (0.500, 0.835)),
    )


def test_vehicle_map_renders_vector_suv_without_external_assets(application):
    view = Vehicle2DView()
    view.resize(720, 560)
    view.set_speaker_anchors(_anchors())
    view.show()
    application.processEvents()

    image = view.grab().toImage()
    assert not image.isNull()
    assert image.width() == 720
    sampled_colors = {
        image.pixel(x, y)
        for x in range(0, image.width(), 9)
        for y in range(0, image.height(), 9)
    }
    assert len(sampled_colors) > 80
    view.close()


def test_vehicle_map_markers_select_stable_speaker_ids(application):
    view = Vehicle2DView()
    view.resize(720, 560)
    view.set_speaker_anchors(_anchors())
    view.show()
    application.processEvents()

    spy = QSignalSpy(view.speaker_selected)
    scale, offset_x, offset_y = view._scene_transform()
    x = int(offset_x + 0.225 * 600 * scale)
    y = int(offset_y + 0.405 * 820 * scale)
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=QPoint(x, y))

    assert spy.count() == 1
    assert spy.at(0)[0] == "front_door_left"
    assert view._selected_speaker_id == "front_door_left"
    view.close()


def test_disabled_speaker_slots_are_not_marked_active(application):
    view = Vehicle2DView()
    view.set_speaker_anchors(_anchors())

    class Toggle:
        def __init__(self, enabled):
            self._enabled = enabled

        def isChecked(self):
            return self._enabled

    class Row:
        def __init__(self, position, side, enabled):
            self.position = type("Position", (), {"value": position})()
            self.side = type("Side", (), {"value": side})()
            self.enabled = Toggle(enabled)

    view.set_rows((
        Row("front_pillar", "left", True),
        Row("front_pillar", "right", False),
        Row("front_door", "left", True),
        Row("front_door", "right", False),
        Row("rear_door", "left", False),
        Row("rear_door", "right", False),
        Row("trunk", "center", True),
    ))

    states = {item["id"]: item["enabled"] for item in view._anchors}
    assert states["front_pillar_left"] is True
    assert states["front_pillar_right"] is False
    assert states["front_door_left"] is True
    assert states["rear_door_left"] is False
    assert states["trunk_subwoofer"] is True
