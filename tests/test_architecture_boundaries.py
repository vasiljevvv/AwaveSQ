"""Guard the dependency direction between application layers."""
import ast
from pathlib import Path

SOURCE_ROOT = Path(__file__).parents[1] / "src" / "awavesq"
FORBIDDEN_FOR_CORE = {
    "PySide6", "PyQt6", "PyQt5", "sounddevice", "pyaudio",
    "matplotlib", "awavesq.ui", "awavesq.domain", "awavesq.application",
    "pathlib", "os", "scipy.io",
}
FORBIDDEN_FOR_APPLICATION = {
    "PySide6", "PyQt6", "PyQt5", "matplotlib", "awavesq.ui",
    "openai", "anthropic", "ollama", "llama_cpp",
}
FORBIDDEN_FOR_DOMAIN = {
    "numpy", "scipy", "openai", "anthropic", "ollama", "llama_cpp",
    "awavesq.core", "awavesq.application", "awavesq.infrastructure", "awavesq.ui",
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


def _find_violations(root: Path, forbidden: set[str]) -> set[str]:
    return {
        f"{path.relative_to(SOURCE_ROOT)}: {name}"
        for path in root.rglob("*.py")
        for name in _imports(path)
        if any(name == blocked or name.startswith(blocked + ".") for blocked in forbidden)
    }


def test_core_has_no_hardware_ui_filesystem_or_presentation_dependencies() -> None:
    violations = _find_violations(SOURCE_ROOT / "core", FORBIDDEN_FOR_CORE)
    assert not violations, "\\n".join(sorted(violations))


def test_application_has_no_ui_or_presentation_dependencies() -> None:
    violations = _find_violations(SOURCE_ROOT / "application", FORBIDDEN_FOR_APPLICATION)
    assert not violations, "\\n".join(sorted(violations))



def test_domain_has_no_numeric_framework_ai_provider_or_outer_layer_dependencies() -> None:
    violations = _find_violations(SOURCE_ROOT / "domain", FORBIDDEN_FOR_DOMAIN)
    assert not violations, "\\n".join(sorted(violations))
