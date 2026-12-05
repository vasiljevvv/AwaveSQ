from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlComponent, QQmlEngine


_APP: QGuiApplication | None = None


def test_vehicle_qml_scene_compiles_with_installed_qt_quick_3d() -> None:
    global _APP
    _APP = QGuiApplication.instance() or QGuiApplication([])

    scene = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "awavesq"
        / "ui"
        / "qml"
        / "VehicleScene.qml"
    )
    engine = QQmlEngine()
    component = QQmlComponent(engine)
    component.loadUrl(QUrl.fromLocalFile(str(scene)))

    assert component.status() == QQmlComponent.Status.Ready, "\n".join(
        error.toString() for error in component.errors()
    )
