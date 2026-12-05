"""Reusable, honest capability workspaces for the AwaveSQ desktop shell.

These widgets are presentation-only. They intentionally contain no audio, DSP or
numerical operations; unavailable workflows are presented as unavailable rather
than simulated.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


def _card(title: str, description: str, state: str) -> QFrame:
    card = QFrame()
    card.setProperty("card", True)
    layout = QVBoxLayout(card)
    layout.setContentsMargins(15, 13, 15, 13)
    layout.setSpacing(7)

    heading = QLabel(title)
    heading.setStyleSheet("font-size: 11pt; font-weight: 650; color: #f1f5f9;")
    body = QLabel(description)
    body.setObjectName("muted")
    body.setWordWrap(True)
    status = QLabel(state)
    status.setStyleSheet("font-size: 9pt; font-weight: 600; color: #e7b968;")
    layout.addWidget(heading)
    layout.addWidget(body)
    layout.addWidget(status)
    return card


def build_workspace_page(
    title: str,
    description: str,
    capabilities: Sequence[tuple[str, str, str]],
    *,
    empty_title: str | None = None,
    empty_description: str | None = None,
) -> QWidget:
    """Build a responsive workspace landing page from presentation-only content."""
    page = QWidget()
    root = QVBoxLayout(page)
    root.setContentsMargins(20, 18, 20, 20)
    root.setSpacing(14)

    heading = QLabel(title)
    heading.setObjectName("pageTitle")
    subtitle = QLabel(description)
    subtitle.setObjectName("muted")
    subtitle.setWordWrap(True)
    root.addWidget(heading)
    root.addWidget(subtitle)

    grid_host = QWidget()
    grid = QGridLayout(grid_host)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(12)
    grid.setVerticalSpacing(12)
    for index, (card_title, card_description, state) in enumerate(capabilities):
        grid.addWidget(
            _card(card_title, card_description, state),
            index // 2,
            index % 2,
        )
    root.addWidget(grid_host)

    if empty_title:
        panel = QFrame()
        panel.setProperty("panel", True)
        panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(18, 18, 18, 18)
        panel_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_heading = QLabel(empty_title)
        empty_heading.setStyleSheet("font-size: 12pt; font-weight: 650;")
        empty_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_text = QLabel(empty_description or "")
        empty_text.setObjectName("muted")
        empty_text.setWordWrap(True)
        empty_text.setMaximumWidth(620)
        empty_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        panel_layout.addWidget(empty_heading)
        panel_layout.addWidget(empty_text)
        root.addWidget(panel, 1)
    else:
        root.addStretch(1)

    return page
