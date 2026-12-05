from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UI_SOURCE = ROOT / "src" / "awavesq" / "ui"


def test_application_uses_the_vector_2_5d_vehicle_map() -> None:
    source = (UI_SOURCE / "main_window.py").read_text(encoding="utf-8")
    assert "Vehicle2DView" in source
    assert "set_speaker_anchors" in source
    assert "_VEHICLE_SLOT_LOOKUP" in source
    assert "Vehicle3DView" not in source
    assert "set_vehicle_model" not in source


def test_vehicle_map_has_seven_normalized_interactive_speaker_zones() -> None:
    source = (UI_SOURCE / "main_window.py").read_text(encoding="utf-8")
    for slot in (
        "front_pillar_left",
        "front_pillar_right",
        "front_door_left",
        "front_door_right",
        "rear_door_left",
        "rear_door_right",
        "trunk_subwoofer",
    ):
        assert f'"{slot}"' in source

    view_source = (UI_SOURCE / "vehicle_2d_view.py").read_text(encoding="utf-8")
    assert "speaker_selected = Signal(str)" in view_source
    assert "mousePressEvent" in view_source
    assert "QPainterPath" in view_source
    assert "QLinearGradient" in view_source
    assert "RuntimeLoader" not in view_source
    assert "QQuickView" not in view_source


def test_2d_vehicle_map_is_independent_of_glb_and_quick3d_assets() -> None:
    source = (UI_SOURCE / "vehicle_2d_view.py").read_text(encoding="utf-8")
    assert ".glb" not in source
    assert ".gltf" not in source
    assert "Qt Quick 3D" not in source
