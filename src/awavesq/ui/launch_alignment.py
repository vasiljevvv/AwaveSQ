"""Windows launcher for the dedicated Awave Align application."""
from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication, QMessageBox

from awavesq.ui.reference_alignment_app import ReferenceAlignmentWindow


def main() -> int:
    if sys.platform != "win32":
        application = QApplication(sys.argv)
        QMessageBox.critical(
            None,
            "Awave Align",
            "Awave Align currently requires Windows 11 and the Windows WASAPI audio backend.",
        )
        return 2

    application = QApplication(sys.argv)
    application.setApplicationName("Awave Align")
    application.setOrganizationName("AwaveSQ")
    try:
        from awavesq.infrastructure.windows_audio import WindowsAudioBackend

        backend = WindowsAudioBackend()
    except Exception as exc:
        QMessageBox.critical(
            None,
            "Awave Align — ошибка аудиосистемы",
            f"Не удалось инициализировать Windows WASAPI: {type(exc).__name__}: {exc}",
        )
        return 2
    window = ReferenceAlignmentWindow(backend, backend)
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
