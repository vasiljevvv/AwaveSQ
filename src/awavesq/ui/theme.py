"""Shared visual tokens and stylesheet for the replaceable PySide6 presentation layer."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase, QRawFont

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background: #0b111b;
    color: #e7edf5;
    font-family: "{font_family}";
    font-size: 10pt;
}
QMenuBar {
    background: #111b29; color: #dce6f2;
    border-bottom: 1px solid #29394e; padding: 3px 6px;
}
QMenuBar::item { padding: 6px 11px; border-radius: 5px; background: transparent; }
QMenuBar::item:selected, QMenuBar::item:pressed { background: #263d58; color: #ffffff; }
QMenu {
    background: #142236; color: #e7edf5; border: 1px solid #3a526e;
    padding: 5px; border-radius: 7px;
}
QMenu::item { padding: 7px 28px 7px 12px; border-radius: 4px; }
QMenu::item:selected { background: #28527b; color: #ffffff; }
QMenu::separator { height: 1px; background: #30445c; margin: 5px 7px; }
QWidget#appHeader { background: #111d2b; border: 1px solid #2a3d54; border-radius: 10px; }
QLabel#appTitle { color: #f8fafc; font-size: 21pt; font-weight: 750; letter-spacing: 0.3px; }
QLabel#pageTitle { color: #f8fafc; font-size: 17pt; font-weight: 700; }
QLabel#sectionTitle { color: #e8f0fa; font-size: 12pt; font-weight: 650; }
QLabel#muted { color: #9eafc3; font-size: 9pt; }
QLabel#statusBarText { color: #a8b8cb; border-top: 1px solid #29394e; padding-top: 7px; font-size: 9pt; }
QListWidget#navigation {
    background: #101b29; border: 1px solid #29394e; border-radius: 10px;
    padding: 6px; outline: 0;
}
QListWidget#navigation::item {
    padding: 10px 11px; border-radius: 6px; margin: 2px 0;
    color: #b7c5d6; font-size: 10pt; font-weight: 550;
}
QListWidget#navigation::item:selected {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #24547d, stop:1 #1b3d5d);
    color: #ffffff; border: 1px solid #4779a8;
}
QListWidget#navigation::item:hover:!selected { background: #1b2c40; color: #f5f8fc; }
QFrame[card="true"] { background: #142238; border: 1px solid #2c415b; border-radius: 10px; }
QFrame[panel="true"] { background: #111d2d; border: 1px solid #293d54; border-radius: 10px; }
QPushButton {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #35658f, stop:0.48 #28547d, stop:1 #1d4165);
    color: #f8fbff; border: 1px solid #527da5; border-bottom: 3px solid #102c48;
    border-radius: 6px; padding: 5px 12px; min-height: 27px;
    font-size: 9.5pt; font-weight: 650;
}
QPushButton:hover:enabled {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #477eaa, stop:0.5 #32648f, stop:1 #28547d);
    border-color: #78a5cc;
}
QPushButton:pressed:enabled {
    background: #1a3b5b; border: 1px solid #41698d; border-top: 3px solid #102c48;
    padding-top: 7px; padding-bottom: 3px;
}
QPushButton:focus:enabled { outline: none; border-color: #73c8d6; }
QPushButton:disabled {
    background: #1b2837; color: #718197; border: 1px solid #2b3a4d;
    border-bottom: 2px solid #172231;
}
QPushButton#primaryAction {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #278b91, stop:1 #17636c);
    border-color: #50a8aa; border-bottom-color: #0e4249;
}
QPushButton#primaryAction:hover:enabled { background: #2b9ba0; }
QPushButton#dangerAction {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #98514f, stop:1 #713b3a);
    border-color: #b87570; border-bottom-color: #4a2828;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: #101b29; border: 1px solid #3a5069; border-radius: 6px;
    padding: 5px 8px; min-height: 25px; color: #e7edf5; selection-background-color: #2d638f;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #65b9c8; background: #132337;
}
QComboBox { padding-right: 28px; }
QComboBox::drop-down {
    subcontrol-origin: padding; subcontrol-position: top right; width: 25px;
    border-left: 1px solid #344b63; border-top-right-radius: 5px; border-bottom-right-radius: 5px;
    background: #1b3047;
}
QComboBox::down-arrow { width: 8px; height: 8px; }
QComboBox QAbstractItemView {
    background: #142236; color: #e7edf5; border: 1px solid #3a526e;
    selection-background-color: #28527b; outline: 0; padding: 4px;
}
QCheckBox { spacing: 8px; color: #d5e0ed; }
QCheckBox::indicator {
    width: 16px; height: 16px; border-radius: 4px; border: 1px solid #58708b;
    background: #101b29;
}
QCheckBox::indicator:checked { background: #267c83; border: 1px solid #62c2c1; }
QTableWidget {
    background: #101b29; alternate-background-color: #152438;
    border: 1px solid #293d54; border-radius: 8px; gridline-color: #29394e;
    selection-background-color: #234b70; selection-color: #ffffff;
}
QHeaderView::section {
    background: #1a2b40; color: #cbd6e4; padding: 7px 8px; border: 0;
    border-bottom: 1px solid #354c66; font-weight: 650;
}
QScrollArea { border: 0; }
QTabWidget::pane { border: 1px solid #2c4058; border-radius: 7px; top: -1px; }
QTabBar::tab {
    background: #111d2d; color: #a8b8cb; padding: 8px 15px; margin-right: 3px;
    border: 1px solid #293d54; border-bottom: 0; border-top-left-radius: 5px; border-top-right-radius: 5px;
}
QTabBar::tab:selected { background: #234b70; color: #ffffff; border-color: #426d93; }
QTabBar::tab:hover:!selected { background: #1a2b40; color: #e8f0fa; }
QToolButton {
    background: #1b3047; color: #e7edf5; border: 1px solid #3b5672;
    border-bottom: 3px solid #10263d; border-radius: 6px; padding: 6px 9px;
}
QToolButton:hover { background: #294b6b; }
QToolButton:pressed { background: #14283e; border-bottom-width: 1px; padding-top: 8px; }
QToolTip { background: #1b2b40; color: #f8fafc; border: 1px solid #47617f; padding: 5px; }
"""

_PREFERRED_FONTS = (
    "Segoe UI Variable",
    "Segoe UI",
    "Noto Sans",
    "Arial",
    "Tahoma",
    "Microsoft Sans Serif",
    "DejaVu Sans",
)
_REQUIRED_GLYPHS = tuple(map(ord, "АяЁё№₽ΔΩµ°→←↑↓"))


def _register_bundled_font() -> None:
    """Register bundled Noto Sans only when present beside the application."""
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
    """Return a font with verified Latin, Cyrillic and engineering glyph coverage."""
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
        "AwaveSQ requires an installed UI font with Cyrillic and engineering glyph support "
        "(for example Segoe UI, Arial or Noto Sans)."
    )


def apply_dark_theme(widget: object) -> str:
    """Apply a consistent typography scale and tactile dark control theme."""
    family = resolve_ui_font_family()
    font = QFont(family)
    font.setPointSizeF(9.5)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    setter = getattr(widget, "setFont", None)
    if callable(setter):
        setter(font)
    stylesheet_setter = getattr(widget, "setStyleSheet", None)
    if callable(stylesheet_setter):
        stylesheet_setter(DARK_STYLESHEET.replace("{font_family}", family))
    return family
