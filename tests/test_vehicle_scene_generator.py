from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "tools" / "generate_vehicle_scene.py"


def test_vehicle_scene_generator_is_valid_python_without_blender_imports_at_module_load() -> None:
    source = GENERATOR.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert "bpy" in imports
    assert any(node.module == "mathutils" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom))
    compile(tree, str(GENERATOR), "exec")


def test_generator_declares_stable_speaker_anchor_ids() -> None:
    source = GENERATOR.read_text(encoding="utf-8")
    for speaker_id in (
        "front_left_tweeter",
        "front_right_tweeter",
        "front_left_midbass",
        "front_right_midbass",
        "rear_left",
        "rear_right",
        "subwoofer",
    ):
        assert f'("{speaker_id}"' in source


def test_generator_exports_glb_and_marks_non_oem_status() -> None:
    source = GENERATOR.read_text(encoding="utf-8")
    assert 'export_format="GLB"' in source
    assert "not an OEM CAD reconstruction" in source


def test_generator_supports_optional_preview_rendering() -> None:
    source = GENERATOR.read_text(encoding="utf-8")
    assert 'parser.add_argument("--preview"' in source
    assert 'scene.render.engine = "CYCLES"' in source
    assert 'scene.cycles.device = "CPU"' in source
    assert "bpy.ops.render.render(write_still=True)" in source
