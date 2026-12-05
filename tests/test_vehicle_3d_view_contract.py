from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UI_SOURCE = ROOT / "src" / "awavesq" / "ui"


def test_vehicle_scene_uses_runtime_gltf_loader() -> None:
    scene = UI_SOURCE / "qml" / "VehicleScene.qml"
    source = scene.read_text(encoding="utf-8")

    assert "import QtQuick3D.AssetUtils" in source
    assert "RuntimeLoader" in source
    assert "source: root.vehicleModelUrl" in source
    assert "Repeater3D" in source
    assert "speakerActivated" in source
    assert "vehicleLoadError" in source


def test_qml_design_tokens_define_the_dark_visual_system() -> None:
    tokens = UI_SOURCE / "qml" / "DesignTokens.qml"
    source = tokens.read_text(encoding="utf-8")
    for token in (
        "canvas", "surface", "surfaceRaised", "border", "textPrimary",
        "textMuted", "accent", "speakerSelected", "space4", "radiusMedium",
    ):
        assert "property" in source and token in source


def test_vehicle_view_loads_original_glb_without_blender_conversion() -> None:
    source = (UI_SOURCE / "vehicle_3d_view.py").read_text(encoding="utf-8")
    assert "set_vehicle_model" in source
    assert "RuntimeLoader" in (UI_SOURCE / "qml" / "VehicleScene.qml").read_text(
        encoding="utf-8"
    )
    assert 'if path.suffix.casefold() not in {".glb", ".gltf"}:' in source


def test_application_uses_the_ready_vehicle_view_in_both_configuration_workspaces() -> None:
    source = (UI_SOURCE / "main_window.py").read_text(encoding="utf-8")
    assert "Vehicle3DView" in source
    assert "set_speaker_anchors" in source
    assert "VehicleLayout" not in source
    assert "RuntimeLoader" not in source
    assert "_VEHICLE_SLOT_LOOKUP" in source


def test_vehicle_view_uses_native_qquickview_embedding_for_quick3d() -> None:
    source = (UI_SOURCE / "vehicle_3d_view.py").read_text(encoding="utf-8")

    assert "from PySide6.QtQuick import QQuickView" in source
    assert "QWidget.createWindowContainer(self._quick_view, self)" in source
    assert "QQuickWidget" not in source
