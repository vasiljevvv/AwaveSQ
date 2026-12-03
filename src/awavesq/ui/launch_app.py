"""Launcher for the main AwaveSQ desktop workspace."""
from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from awavesq.application.project_session import ActiveProjectSession
from awavesq.infrastructure.assistant_conversation import (
    build_windows_assistant_conversation_service,
)
from awavesq.infrastructure.cloud_provider_settings_service import (
    build_windows_cloud_provider_settings_service,
)
from awavesq.infrastructure.project_storage import ProjectArchiveStorage
from awavesq.ui.main_window import AwaveSQMainWindow


def main() -> int:
    application = QApplication(sys.argv)
    application.setApplicationName("AwaveSQ")
    application.setOrganizationName("AwaveSQ")
    project_session = ActiveProjectSession()
    assistant_factory = None
    if sys.platform == "win32":
        def assistant_factory():
            return build_windows_assistant_conversation_service(project_session)
    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        project_session=project_session,
        provider_settings_factory=build_windows_cloud_provider_settings_service,
        assistant_service_factory=assistant_factory,
    )
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
