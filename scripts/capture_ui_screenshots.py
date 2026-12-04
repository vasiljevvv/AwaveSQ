"""Capture deterministic screenshots of the real AwaveSQ PySide6 desktop UI.

This script runs on the Windows CI runner with the offscreen Qt platform. It
instantiates the production main window and captures the actual widgets; it
does not draw mockups or replace application screens with hand-built images.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QFont, QFontDatabase, QRawFont  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from awavesq.infrastructure.project_storage import ProjectArchiveStorage  # noqa: E402
from awavesq.ui.main_window import AwaveSQMainWindow  # noqa: E402


def capture(window: AwaveSQMainWindow, destination: Path) -> None:
    """Render the currently selected production page and save the full window."""
    QApplication.processEvents()
    pixmap = window.grab()
    if pixmap.isNull() or not pixmap.save(str(destination), "PNG"):
        raise RuntimeError(f"Could not capture UI screenshot: {destination}")
    if destination.stat().st_size < 10_000:
        raise RuntimeError(f"Screenshot unexpectedly small: {destination}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/awavesq-ui"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    application = QApplication.instance() or QApplication(["AwaveSQ screenshot capture"])
    application.setApplicationName("AwaveSQ")
    families = QFontDatabase.families()
    candidates = ("Segoe UI", "Arial", "Tahoma", "Microsoft Sans Serif", "Noto Sans", "DejaVu Sans")
    required = tuple(map(ord, "АяЁё№"))
    selected_family = None
    for family in candidates:
        if family not in families:
            continue
        raw_font = QRawFont.fromFont(QFont(family))
        if raw_font.isValid() and all(raw_font.supportsCharacter(codepoint) for codepoint in required):
            selected_family = family
            break
    if selected_family is None:
        raise RuntimeError(
            "No installed UI font provides Cyrillic glyphs; refusing to publish tofu screenshots. "
            f"Available font families: {', '.join(families)}"
        )
    application.setFont(QFont(selected_family, 10))
    print(f"Screenshot font: {selected_family} (Cyrillic coverage verified)")
    window = AwaveSQMainWindow(storage=ProjectArchiveStorage())
    window.resize(1600, 1000)
    window.show()
    QApplication.processEvents()

    captures = (
        ("01-overview.png", 0, None),
        ("02-measurements-mmm-preflight.png", 1, "mmm"),
        ("03-measurements-sweep-preflight.png", 1, "sweep"),
        ("04-analysis.png", 2, None),
    )
    try:
        for filename, page_index, mode in captures:
            window.navigation.setCurrentRow(page_index)
            if mode is not None:
                window.measurement_mode_combo.setCurrentIndex(
                    window.measurement_mode_combo.findData(mode)
                )
            QApplication.processEvents()
            capture(window, args.output_dir / filename)
    finally:
        window.close()
        QApplication.processEvents()

    produced = sorted(args.output_dir.glob("*.png"))
    if len(produced) != len(captures):
        raise RuntimeError(
            f"Expected {len(captures)} screenshots, found {len(produced)}."
        )
    for screenshot in produced:
        print(f"Captured {screenshot} ({screenshot.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
