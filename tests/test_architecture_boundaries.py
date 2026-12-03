"""Guard the dependency direction between application layers."""
import ast
from pathlib import Path

SOURCE_ROOT = Path(__file__).parents[1] / "src" / "awavesq"
FORBIDDEN_FOR_CORE = {
    "PySide6", "PyQt6", "PyQt5", "sounddevice", "pyaudio",
    "matplotlib", "awavesq.ui",
}
FORBIDDEN_FOR_APPLICATION = {
    "PySide6", "PyQt6", "PyQt5", "matplotlib", "awavesq.ui",
}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def test_core_has_no_hardware_ui_or_presentation_dependencies() -> None:
    core = SOURCE_ROOT / "core"
    violations = {
        f"{path.relative_to(SOURCE_ROOT)}: {name}"
        for path in core.rglob("*.py")
        for name in _imports(path)
        if any(name == blocked or name.startswith(blocked + ".") for blocked in FORBIDDEN_FOR_CORE)
    }
    assert not violations, "\n".join(sorted(violations))


def test_application_has_no_ui_or_presentation_dependencies() -> None:
    application = SOURCE_ROOT / "application"
    violations = {
        f"{path.relative_to(SOURCE_ROOT)}: {name}"
        for path in application.rglob("*.py")
        for name in _imports(path)
        if any(name == blocked or name.startswith(blocked + ".") for blocked in FORBIDDEN_FOR_APPLICATION)
    }
    assert not violations, "\n".join(sorted(violations))
