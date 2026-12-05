from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UI_SOURCE = ROOT / "src" / "awavesq" / "ui"


def test_vehicle_scene_is_packaged_and_uses_qt_quick_3d() -> None:
    scene = UI_SOURCE / "qml" / "VehicleScene.qml"

    assert scene.is_file()
    source = scene.read_text(encoding="utf-8")
    assert "import QtQuick3D" in source
    assert "View3D" in source
    assert "Repeater3D" in source
    assert "speakerActivated" in source
    assert "vehicleModelUrl" in source
    assert "DesignTokens" in source


def test_qml_design_tokens_define_the_dark_visual_system() -> None:
    tokens = UI_SOURCE / "qml" / "DesignTokens.qml"

    assert tokens.is_file()
    source = tokens.read_text(encoding="utf-8")
    for token in (
        "canvas",
        "surface",
        "surfaceRaised",
        "border",
        "textPrimary",
        "textMuted",
        "accent",
        "speakerSelected",
        "space4",
        "radiusMedium",
    ):
        assert f"property" in source and token in source


def test_vehicle_view_does_not_fake_a_vehicle_when_asset_is_missing() -> None:
    source = (UI_SOURCE / "vehicle_3d_view.py").read_text(encoding="utf-8")

    assert "set_vehicle_model" in source
    assert "FileNotFoundError" in source
    assert "must not ship a fabricated vehicle mesh" in source


def test_vehicle_model_loader_accepts_only_glb_and_gltf() -> None:
    source = (UI_SOURCE / "vehicle_3d_view.py").read_text(encoding="utf-8")

    assert 'if path.suffix.casefold() not in {".glb", ".gltf"}:' in source
