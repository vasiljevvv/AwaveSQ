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


def test_vehicle_geometry_uses_separate_glazing_and_open_side_apertures() -> None:
    source = GENERATOR.read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    shell_source = ast.get_source_segment(source, functions["lofted_body_shell"])
    glazing_source = ast.get_source_segment(source, functions["build_side_glazing"])
    canopy_source = ast.get_source_segment(source, functions["build_roof_canopy"])
    assert shell_source is not None and glazing_source is not None and canopy_source is not None
    assert "mesh.materials.append(GLASS)" not in shell_source
    assert "build_roof_canopy()" in ast.get_source_segment(source, functions["build_body"])
    assert "mesh_panel(" in glazing_source
    assert "Side window glass" in glazing_source
    assert "Continuous sculpted roof canopy" in canopy_source


def test_generator_has_runtime_geometry_and_anchor_audit() -> None:
    source = GENERATOR.read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert "audit_generated_scene" in functions
    audit_source = ast.get_source_segment(source, functions["audit_generated_scene"])
    assert audit_source is not None
    for invariant in (
        "Sculpted lower body shell",
        "Continuous sculpted roof canopy",
        "Side window glass",
        "speaker_id",
        "dimensions.x",
        "dimensions.y",
    ):
        assert invariant in audit_source
    assert "audit_generated_scene()" in source
