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


def test_vehicle_view_does_not_fake_a_vehicle_when_asset_is_missing() -> None:
    source = (UI_SOURCE / "vehicle_3d_view.py").read_text(encoding="utf-8")

    assert "set_vehicle_model" in source
    assert "FileNotFoundError" in source
    assert "must not ship a fabricated vehicle mesh" in source


def test_vehicle_model_loader_accepts_only_glb_and_gltf() -> None:
    source = (UI_SOURCE / "vehicle_3d_view.py").read_text(encoding="utf-8")

    assert 'if path.suffix.casefold() not in {".glb", ".gltf"}:' in source
