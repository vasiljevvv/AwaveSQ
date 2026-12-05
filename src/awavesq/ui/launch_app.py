"""Launcher for the main AwaveSQ desktop workspace."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

_IMPORT_STARTED = perf_counter()

from PySide6.QtCore import QStandardPaths, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from awavesq.application.project_session import ActiveProjectSession  # noqa: E402
from awavesq.infrastructure.assistant_conversation import (  # noqa: E402
    build_windows_assistant_conversation_service,
)
from awavesq.infrastructure.cloud_provider_settings_service import (  # noqa: E402
    build_windows_cloud_provider_settings_service,
)
from awavesq.infrastructure.ollama_local_model import OllamaLocalConfig, OllamaLocalModel  # noqa: E402
from awavesq.infrastructure.project_storage import ProjectArchiveStorage  # noqa: E402
from awavesq.infrastructure.microphone_calibration_store import MicrophoneCalibrationStore  # noqa: E402
from awavesq.ui.main_window import AwaveSQMainWindow  # noqa: E402


def main() -> int:
    process_started = _IMPORT_STARTED
    main_started = perf_counter()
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
    window_started = perf_counter()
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
    window_constructed = perf_counter()
    window.show()
    window_shown = perf_counter()

    profile_path = Path(
        QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    ) / "startup_profile.json"

    def write_startup_profile(audio_backend_ms: float | None = None) -> None:
        profile = {
            "platform": sys.platform,
            "python_imports_ms": round((main_started - process_started) * 1000, 1),
            "qapplication_ms": round((window_started - main_started) * 1000, 1),
            "main_window_construction_ms": round((window_constructed - window_started) * 1000, 1),
            "show_ms": round((window_shown - window_constructed) * 1000, 1),
            "time_to_window_ms": round((window_shown - process_started) * 1000, 1),
            "audio_backend_ms": (
                round(audio_backend_ms, 1) if audio_backend_ms is not None else None
            ),
        }
        try:
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            profile_path.write_text(
                json.dumps(profile, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            # Startup diagnostics must never prevent the application from opening.
            pass

    write_startup_profile()

    def initialize_audio_backend() -> None:
        audio_started = perf_counter()
        # Load PortAudio only after Qt has painted the main window. On some
        # Windows systems loading/querying audio drivers can stall startup.
        if sys.platform != "win32":
            return
        try:
            from awavesq.infrastructure.windows_audio import WindowsAudioBackend

            backend = WindowsAudioBackend()
        except Exception as exc:
            window.set_audio_backend_error(f"{type(exc).__name__}: {exc}")
            write_startup_profile((perf_counter() - audio_started) * 1000)
            return
        window.set_audio_ports(
            backend,
            backend,
            on_discovery_finished=lambda: write_startup_profile(
                (perf_counter() - audio_started) * 1000
            ),
        )

    QTimer.singleShot(150, initialize_audio_backend)
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
