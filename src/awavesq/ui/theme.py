"""Shared visual tokens and stylesheet for the replaceable PySide6 presentation layer."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase, QRawFont

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background: #0d1420;
    color: #e6edf6;
    font-family: "{font_family}";
    font-size: 9pt;
}
QWidget#appHeader { background: #101b2b; border: 1px solid #25364d; border-radius: 9px; }
QLabel#appTitle { color: #f8fafc; font-size: 17pt; font-weight: 700; }
QLabel#pageTitle { color: #f8fafc; font-size: 15pt; font-weight: 650; }
QLabel#muted { color: #9aaabd; }
QLabel#statusBarText { color: #9aaabd; border-top: 1px solid #25364d; padding-top: 7px; }
QListWidget#navigation {
    background: #111d2d; border: 1px solid #25364d; border-radius: 9px;
    padding: 4px; outline: 0;
}
QListWidget#navigation::item { padding: 7px 8px; border-radius: 5px; margin: 1px 0; }
QListWidget#navigation::item:selected { background: #244b78; color: #ffffff; }
QListWidget#navigation::item:hover:!selected { background: #1a2b40; }
QFrame[card="true"] { background: #142238; border: 1px solid #293d57; border-radius: 9px; }
QFrame[panel="true"] { background: #111d2d; border: 1px solid #25364d; border-radius: 9px; }
QPushButton {
    background: #1c3c61; color: #f8fafc; border: 1px solid #31577f;
    border-radius: 5px; padding: 4px 8px; min-height: 24px; font-size: 9pt; font-weight: 600;
}
QPushButton:hover:enabled { background: #27517d; }
QPushButton:disabled { background: #182638; color: #718096; border-color: #29394c; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: #111d2d; border: 1px solid #344861; border-radius: 5px;
    padding: 3px 5px; min-height: 22px; color: #e6edf6;
}
QTableWidget {
    background: #111d2d; alternate-background-color: #16263a;
    border: 1px solid #25364d; border-radius: 8px; gridline-color: #25364d;
}
QHeaderView::section {
    background: #1a2b40; color: #cbd6e4; padding: 4px 6px; border: 0;
}
QScrollArea { border: 0; }
QTabWidget::pane { border: 1px solid #25364d; border-radius: 5px; top: -1px; }
QTabBar::tab { background: #111d2d; color: #9aaabd; padding: 5px 13px; margin-right: 2px; border: 1px solid #25364d; border-bottom: 0; }
QTabBar::tab:selected { background: #1c3c61; color: #ffffff; }
QTabBar::tab:hover:!selected { background: #1a2b40; }
QToolButton { padding: 3px; }
QToolTip { background: #1b2b40; color: #f8fafc; border: 1px solid #47617f; }
"""

_PREFERRED_FONTS = (
    "Segoe UI",
    "Arial",
    "Tahoma",
    "Microsoft Sans Serif",
    "Noto Sans",
    "DejaVu Sans",
)
_REQUIRED_GLYPHS = tuple(map(ord, "АяЁё№"))


def _register_bundled_font() -> None:
    """Register the bundled Noto Sans font when packaged with the application."""
    font_path = (
        Path(__file__).resolve().parents[1]
        / "assets"
        / "fonts"
        / "NotoSans[wdth,wght].ttf"
    )
    if font_path.is_file():
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        if font_id < 0:
            raise RuntimeError(f"Could not load bundled UI font: {font_path}")


def resolve_ui_font_family() -> str:
    """Return a font with verified Latin and Russian glyph coverage."""
    _register_bundled_font()
    available = set(QFontDatabase.families())
    for family in _PREFERRED_FONTS:
        if family not in available:
            continue
        raw_font = QRawFont.fromFont(QFont(family))
        if raw_font.isValid() and all(
            raw_font.supportsCharacter(codepoint) for codepoint in _REQUIRED_GLYPHS
        ):
            return family
    raise RuntimeError(
        "AwaveSQ requires an installed UI font with Cyrillic support "
        "(for example Segoe UI, Arial or Noto Sans)."
    )


def apply_dark_theme(widget: object) -> str:
    """Apply the shared theme and a font verified to contain Cyrillic glyphs."""
    family = resolve_ui_font_family()
    font = QFont(family)
    font.setPointSize(10)
    setter = getattr(widget, "setFont", None)
    if callable(setter):
        setter(font)
    stylesheet_setter = getattr(widget, "setStyleSheet", None)
    if callable(stylesheet_setter):
        stylesheet_setter(DARK_STYLESHEET.replace("{font_family}", family))
    return family
