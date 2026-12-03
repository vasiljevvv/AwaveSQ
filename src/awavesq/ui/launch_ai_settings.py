"""Standalone launcher for the cloud-provider settings page."""
from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication, QMainWindow

from awavesq.infrastructure.cloud_provider_settings_service import (
    build_windows_cloud_provider_settings_service,
)
from awavesq.ui.ai_provider_settings import CloudProviderSettingsWidget


def main() -> int:
    if sys.platform != "win32":
        raise SystemExit(
            "The current desktop credential adapter requires Windows Credential Manager."
        )
    application = QApplication(sys.argv)
    application.setApplicationName("AwaveSQ")
    application.setOrganizationName("AwaveSQ")
    window = QMainWindow()
    window.setWindowTitle("AwaveSQ — AI providers")
    window.setCentralWidget(
        CloudProviderSettingsWidget(build_windows_cloud_provider_settings_service())
    )
    window.resize(760, 620)
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
