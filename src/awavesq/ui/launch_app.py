"""Launcher for the main AwaveSQ desktop workspace."""
from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from awavesq.ui.main_window import AwaveSQMainWindow


def main() -> int:
    application = QApplication(sys.argv)
    application.setApplicationName("AwaveSQ")
    application.setOrganizationName("AwaveSQ")
    window = AwaveSQMainWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
