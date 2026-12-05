from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from awavesq.ui.agent_status import AgentStatusWidget


@pytest.fixture
def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_agent_status_shows_reported_download_progress(application, tmp_path) -> None:
    status_dir = tmp_path / "AwaveSQ"
    status_dir.mkdir()
    (status_dir / "agent-status.json").write_text(
        json.dumps(
            {
                "state": "downloading_model",
                "stage": "model",
                "message": "Загрузка модели qwen3:8b — 42%",
                "progress": 42,
            }
        ),
        encoding="utf-8",
    )
    widget = AgentStatusWidget(
        status_directory=status_dir,
        installer_script=tmp_path / "missing.ps1",
        auto_start=False,
        platform_name="linux",
    )

    assert widget.state == "running"
    assert widget.label.text() == "Загрузка модели qwen3:8b — 42%"
    assert widget.progress.isHidden() is False
    assert widget.progress.value() == 42
    assert widget.retry_button.isHidden()

    widget.close()



def test_agent_status_displays_network_preflight(application, tmp_path) -> None:
    status_dir = tmp_path / "AwaveSQ"
    status_dir.mkdir()
    (status_dir / "agent-status.json").write_text(
        json.dumps(
            {
                "state": "checking_network",
                "stage": "network",
                "message": "Проверка DNS и HTTPS для Ollama…",
                "progress": None,
            }
        ),
        encoding="utf-8",
    )
    widget = AgentStatusWidget(
        status_directory=status_dir,
        installer_script=tmp_path / "missing.ps1",
        auto_start=False,
        platform_name="linux",
    )

    assert widget.state == "running"
    assert widget.label.text() == "Проверка DNS и HTTPS для Ollama…"
    assert widget.progress.minimum() == 0
    assert widget.progress.maximum() == 0

    widget.close()

def test_agent_status_keeps_ready_icon_after_restart(application, tmp_path) -> None:
    status_dir = tmp_path / "AwaveSQ"
    status_dir.mkdir()
    (status_dir / "agent-ready.txt").write_text("qwen3:8b", encoding="utf-8")
    widget = AgentStatusWidget(
        status_directory=status_dir,
        installer_script=tmp_path / "missing.ps1",
        auto_start=False,
        platform_name="linux",
    )

    assert widget.state == "ready"
    assert widget.icon.text() == "✓"
    assert widget.label.text() == "AI-агент готов"
    assert widget.progress.isHidden()

    widget.close()


def test_agent_status_offers_retry_after_installation_error(application, tmp_path) -> None:
    status_dir = tmp_path / "AwaveSQ"
    status_dir.mkdir()
    (status_dir / "agent-status.json").write_text(
        json.dumps(
            {
                "state": "error",
                "stage": "error",
                "message": "Network unavailable",
                "progress": None,
            }
        ),
        encoding="utf-8",
    )
    widget = AgentStatusWidget(
        status_directory=status_dir,
        installer_script=tmp_path / "missing.ps1",
        auto_start=False,
        platform_name="win32",
    )

    assert widget.state == "error"
    assert widget.label.text() == "AI-агент не готов"
    assert widget.retry_button.isHidden() is False

    widget.close()


def test_agent_status_uses_indeterminate_bar_when_percentage_is_unavailable(
    application, tmp_path
) -> None:
    status_dir = tmp_path / "AwaveSQ"
    status_dir.mkdir()
    (status_dir / "agent-status.json").write_text(
        json.dumps(
            {
                "state": "installing_ollama",
                "stage": "ollama",
                "message": "Установка Ollama…",
                "progress": None,
            }
        ),
        encoding="utf-8",
    )
    widget = AgentStatusWidget(
        status_directory=status_dir,
        installer_script=tmp_path / "missing.ps1",
        auto_start=False,
        platform_name="linux",
    )

    assert widget.state == "running"
    assert widget.progress.minimum() == 0
    assert widget.progress.maximum() == 0

    widget.close()
