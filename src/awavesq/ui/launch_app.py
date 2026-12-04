"""Launcher for the main AwaveSQ desktop workspace."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QStandardPaths, QTimer
from PySide6.QtWidgets import QApplication

from awavesq.application.project_session import ActiveProjectSession
from awavesq.infrastructure.assistant_conversation import (
    build_windows_assistant_conversation_service,
)
from awavesq.infrastructure.cloud_provider_settings_service import (
    build_windows_cloud_provider_settings_service,
)
from awavesq.infrastructure.ollama_local_model import OllamaLocalConfig, OllamaLocalModel
from awavesq.infrastructure.project_storage import ProjectArchiveStorage
from awavesq.infrastructure.microphone_calibration_store import MicrophoneCalibrationStore
from awavesq.ui.main_window import AwaveSQMainWindow


def main() -> int:
    application = QApplication(sys.argv)
    application.setApplicationName("AwaveSQ")
    application.setOrganizationName("AwaveSQ")
    project_session = ActiveProjectSession()
    assistant_service_factory = None
    if sys.platform == "win32":
        def create_assistant_service():
            local_model = OllamaLocalModel(OllamaLocalConfig(model="qwen3:8b"))
            return build_windows_assistant_conversation_service(
                project_session,
                local_model=local_model,
            )

        assistant_service_factory = create_assistant_service
    audio_backend = None
    if sys.platform == "win32":
        try:
            audio_backend = WindowsAudioBackend()
        except Exception:
            audio_backend = None
    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        project_session=project_session,
        provider_settings_factory=build_windows_cloud_provider_settings_service,
        assistant_service_factory=assistant_service_factory,
        calibration_store=MicrophoneCalibrationStore(
            Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation))
            / "microphone_calibrations.json"
        ),
    )
    window.show()

    def initialize_audio_backend() -> None:
        # Load PortAudio only after Qt has painted the main window. On some
        # Windows systems loading/querying audio drivers can stall startup.
        if sys.platform != "win32":
            return
        try:
            from awavesq.infrastructure.windows_audio import WindowsAudioBackend

            backend = WindowsAudioBackend()
        except Exception:
            window.set_audio_ports(None, None)
            return
        window.set_audio_ports(backend, backend)

    QTimer.singleShot(150, initialize_audio_backend)
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
