from pathlib import Path

import pytest


_APP = None


def test_vehicle_qml_scene_compiles_with_installed_qt_quick_3d() -> None:
    global _APP
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtQml import QQmlComponent, QQmlEngine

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


def test_workspace_shell_qml_compiles() -> None:
    global _APP
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtQml import QQmlComponent, QQmlEngine

    _APP = QGuiApplication.instance() or QGuiApplication([])
    shell = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "awavesq"
        / "ui"
        / "qml"
        / "WorkspaceShell.qml"
    )
    engine = QQmlEngine()
    component = QQmlComponent(engine)
    component.loadUrl(QUrl.fromLocalFile(str(shell)))

    assert component.status() == QQmlComponent.Status.Ready, "\\n".join(
        error.toString() for error in component.errors()
    )


def test_vehicle_scene_exposes_runtime_loader_status() -> None:
    scene = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "awavesq"
        / "ui"
        / "qml"
        / "VehicleScene.qml"
    )
    source = scene.read_text(encoding="utf-8")
    assert 'property string vehicleLoadStatus: "empty"' in source
    assert 'status === RuntimeLoader.Success ? "success"' in source
    assert "vehicleLoadError" in source
