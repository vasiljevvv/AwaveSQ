"""Persistent local-agent readiness and installation progress indicator."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from PySide6.QtCore import QProcess, QTimer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QWidget


class AgentStatusWidget(QWidget):
    """Poll the installer status file and expose retry/ready state in the app header."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        status_directory: Path | None = None,
        installer_script: Path | None = None,
        auto_start: bool = True,
        platform_name: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._platform_name = platform_name or sys.platform
        self._status_directory = status_directory or Path(
            os.environ.get(
                "LOCALAPPDATA",
                str(Path.home() / "AppData" / "Local"),
            )
        ) / "AwaveSQ"
        self._status_path = self._status_directory / "agent-status.json"
        self._ready_path = self._status_directory / "agent-ready.txt"
        self._installer_script = installer_script or self._default_installer_path()
        self._process = QProcess(self)
        self._process.errorOccurred.connect(self._process_error)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        self.icon = QLabel("…")
        self.icon.setFixedWidth(18)
        self.icon.setToolTip("Состояние локального AI-агента")
        self.label = QLabel("Проверка агента…")
        self.label.setMinimumWidth(118)
        self.progress = QProgressBar()
        self.progress.setFixedSize(112, 12)
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 0)
        self.retry_button = QPushButton("Повторить")
        self.retry_button.setVisible(False)
        self.retry_button.clicked.connect(self.start_setup)
        layout.addWidget(self.icon)
        layout.addWidget(self.label)
        layout.addWidget(self.progress)
        layout.addWidget(self.retry_button)

        self._timer = QTimer(self)
        self._timer.setInterval(750)
        self._timer.timeout.connect(self.refresh_status)
        self._timer.start()
        self.refresh_status()
        if auto_start and self._platform_name == "win32" and not self._status_path.exists():
            self.start_setup()

    @staticmethod
    def _default_installer_path() -> Path:
        if getattr(sys, "frozen", False):
            return Path(sys.executable).resolve().parent / "installer" / "install_local_agent.ps1"
        return Path(__file__).resolve().parents[3] / "installer" / "install_local_agent.ps1"

    @property
    def state(self) -> str:
        return self._state

    def refresh_status(self) -> None:
        if self._ready_path.is_file():
            self._set_ready()
            return
        try:
            payload = json.loads(self._status_path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            if self._process.state() == QProcess.ProcessState.Running:
                self._set_running("Подготовка локального агента…", None)
            else:
                self._set_missing()
            return

        if not isinstance(payload, dict):
            self._set_error("Некорректный статус установки агента")
            return
        state = payload.get("state")
        message = payload.get("message")
        progress = payload.get("progress")
        if state == "ready":
            if self._ready_path.is_file():
                self._set_ready()
            else:
                self._set_error("Не найдена отметка готовности агента")
        elif state == "error":
            self._set_error(str(message or "Не удалось установить AI-агент"))
        elif state in {"checking", "checking_network", "installing_ollama", "starting_ollama", "downloading_model"}:
            valid_progress = (
                progress
                if isinstance(progress, int) and not isinstance(progress, bool) and 0 <= progress <= 100
                else None
            )
            self._set_running(str(message or "Подготовка локального агента…"), valid_progress)
        else:
            self._set_missing()

    def start_setup(self) -> None:
        if self._platform_name != "win32" or self._process.state() == QProcess.ProcessState.Running:
            return
        if not self._installer_script.is_file():
            self._set_error("Не найден сценарий установки агента")
            return
        self._status_directory.mkdir(parents=True, exist_ok=True)
        try:
            self._ready_path.unlink(missing_ok=True)
            self._status_path.unlink(missing_ok=True)
        except OSError:
            self._set_error("Нет доступа к файлам состояния агента")
            return
        self._set_running("Запуск установки агента…", None)
        self._process.start(
            "powershell.exe",
            ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(self._installer_script)],
        )

    def _process_error(self, _error: QProcess.ProcessError) -> None:
        if self._process.error() == QProcess.ProcessError.FailedToStart:
            self._set_error("Не удалось запустить установщик локального агента")

    def _set_running(self, message: str, progress: int | None) -> None:
        self._state = "running"
        self.icon.setText("●")
        self.icon.setStyleSheet("color:#60a5fa;font-size:16px;font-weight:700;")
        self.label.setText(message)
        self.label.setToolTip(message)
        self.progress.setVisible(True)
        if progress is None:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 100)
            self.progress.setValue(progress)
        self.retry_button.setVisible(False)

    def _set_ready(self) -> None:
        self._state = "ready"
        self.icon.setText("✓")
        self.icon.setStyleSheet("color:#22c55e;font-size:17px;font-weight:700;")
        self.icon.setToolTip("Локальный AI-агент готов к работе")
        self.label.setText("AI-агент готов")
        self.label.setToolTip("Ollama и модель qwen3:8b установлены")
        self.progress.setVisible(False)
        self.retry_button.setVisible(False)

    def _set_error(self, message: str) -> None:
        self._state = "error"
        self.icon.setText("!")
        self.icon.setStyleSheet("color:#f87171;font-size:16px;font-weight:700;")
        self.icon.setToolTip(message)
        self.label.setText("AI-агент не готов")
        self.label.setToolTip(message)
        self.progress.setVisible(False)
        self.retry_button.setVisible(True)

    def _set_missing(self) -> None:
        self._state = "missing"
        self.icon.setText("○")
        self.icon.setStyleSheet("color:#fbbf24;font-size:16px;")
        self.icon.setToolTip("Локальный AI-агент ещё не установлен")
        self.label.setText("AI-агент не установлен")
        self.label.setToolTip("Для установки требуется интернет-соединение")
        self.progress.setVisible(False)
        self.retry_button.setVisible(self._platform_name == "win32")
