"""Launcher for the main AwaveSQ desktop workspace."""
from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from awavesq.infrastructure.cloud_provider_settings_service import (
    build_windows_cloud_provider_settings_service,
)
from awavesq.infrastructure.project_storage import ProjectArchiveStorage
from awavesq.ui.main_window import AwaveSQMainWindow


def main() -> int:
    application = QApplication(sys.argv)
    application.setApplicationName("AwaveSQ")
    application.setOrganizationName("AwaveSQ")
    window = AwaveSQMainWindow(
        storage=ProjectArchiveStorage(),
        provider_settings_factory=build_windows_cloud_provider_settings_service,
    )
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
