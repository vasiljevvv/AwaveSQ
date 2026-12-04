"""Shared visual tokens and stylesheet for the replaceable PySide6 presentation layer."""

from __future__ import annotations

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background: #0d1420;
    color: #e6edf6;
    font-family: "Segoe UI";
    font-size: 10pt;
}
QWidget#appHeader { background: #101b2b; border: 1px solid #25364d; border-radius: 9px; }
QLabel#appTitle { color: #f8fafc; font-size: 21pt; font-weight: 700; }
QLabel#pageTitle { color: #f8fafc; font-size: 18pt; font-weight: 650; }
QLabel#muted { color: #9aaabd; }
QLabel#statusBarText { color: #9aaabd; border-top: 1px solid #25364d; padding-top: 7px; }
QListWidget#navigation {
    background: #111d2d; border: 1px solid #25364d; border-radius: 9px;
    padding: 7px; outline: 0;
}
QListWidget#navigation::item { padding: 11px 10px; border-radius: 6px; margin: 2px 0; }
QListWidget#navigation::item:selected { background: #244b78; color: #ffffff; }
QListWidget#navigation::item:hover:!selected { background: #1a2b40; }
QFrame[card="true"] { background: #142238; border: 1px solid #293d57; border-radius: 9px; }
QFrame[panel="true"] { background: #111d2d; border: 1px solid #25364d; border-radius: 9px; }
QPushButton {
    background: #1c3c61; color: #f8fafc; border: 1px solid #31577f;
    border-radius: 6px; padding: 8px 12px; font-weight: 600;
}
QPushButton:hover:enabled { background: #27517d; }
QPushButton:disabled { background: #182638; color: #718096; border-color: #29394c; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: #111d2d; border: 1px solid #344861; border-radius: 5px;
    padding: 6px; color: #e6edf6;
}
QTableWidget {
    background: #111d2d; alternate-background-color: #16263a;
    border: 1px solid #25364d; border-radius: 8px; gridline-color: #25364d;
}
QHeaderView::section {
    background: #1a2b40; color: #cbd6e4; padding: 8px; border: 0;
}
QScrollArea { border: 0; }
QToolTip { background: #1b2b40; color: #f8fafc; border: 1px solid #47617f; }
"""


def apply_dark_theme(widget: object) -> None:
    """Apply the shared theme to a QWidget-like object."""
    setter = getattr(widget, "setStyleSheet", None)
    if callable(setter):
        setter(DARK_STYLESHEET)
