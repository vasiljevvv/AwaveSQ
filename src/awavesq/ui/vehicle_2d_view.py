"""Interactive 2.5D vehicle map for speaker placement.

The illustration is drawn with Qt vector paths and gradients. It has no model,
GPU, external asset, or Qt Quick runtime dependency.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QSizePolicy, QWidget


class Vehicle2DView(QWidget):
    """Vector SUV illustration with independently interactive speaker markers."""

    speaker_selected = Signal(str)

    _SCENE_WIDTH = 600.0
    _SCENE_HEIGHT = 820.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("vehicle2DView")
        self.setMinimumSize(420, 350)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self._anchors: list[dict[str, Any]] = []
        self._selected_speaker_id = ""
        self._zoom = 1.0
        self._hovered_speaker_id = ""

    def set_speaker_anchors(
        self,
        anchors: Iterable[tuple[str, tuple[float, float]]],
    ) -> None:
        prepared = []
        for speaker_id, (x, y) in anchors:
            if not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0:
                raise ValueError("Speaker marker coordinates must be normalized to 0..1.")
            prepared.append({
                "id": speaker_id,
                "x": float(x),
                "y": float(y),
                "enabled": True,
            })
        labels = {
            "front_pillar_left": "FL",
            "front_pillar_right": "FR",
            "front_door_left": "ML",
            "front_door_right": "MR",
            "rear_door_left": "RL",
            "rear_door_right": "RR",
            "trunk_subwoofer": "SUB",
        }
        for anchor in prepared:
            anchor["label"] = labels.get(str(anchor["id"]), "")
        self._anchors = prepared
        self.update()

    def set_rows(self, rows: Iterable[Any]) -> None:
        """Reflect enabled speaker slots in the marker layer."""
        enabled_slots = {
            f"{row.position.value}_{row.side.value}": bool(row.enabled.isChecked())
            for row in rows
        }
        if "trunk_center" in enabled_slots:
            enabled_slots["trunk_subwoofer"] = enabled_slots.pop("trunk_center")
        for anchor in self._anchors:
            anchor["enabled"] = enabled_slots.get(str(anchor["id"]), False)
        self.update()

    def set_selected_speaker(self, speaker_id: str | None) -> None:
        self._selected_speaker_id = speaker_id or ""
        self.update()

    def zoom_by(self, factor: float) -> None:
        if factor <= 0:
            raise ValueError("Zoom factor must be positive.")
        self._zoom = min(1.12, max(0.88, self._zoom * factor))
        self.update()

    def reset_view(self) -> None:
        self._zoom = 1.0
        self.update()

    def sizeHint(self):
        return self.minimumSizeHint()

    def minimumSizeHint(self):
        return self.minimumSize()

    def _scene_transform(self) -> tuple[float, float, float]:
        scale = min(
            self.width() / self._SCENE_WIDTH,
            self.height() / self._SCENE_HEIGHT,
        ) * 0.92 * self._zoom
        offset_x = (self.width() - self._SCENE_WIDTH * scale) / 2.0
        offset_y = (self.height() - self._SCENE_HEIGHT * scale) / 2.0
        return scale, offset_x, offset_y

    @staticmethod
    def _path(points: tuple[tuple[float, float], ...]) -> QPainterPath:
        path = QPainterPath()
        path.moveTo(*points[0])
        for point in points[1:]:
            path.lineTo(*point)
        path.closeSubpath()
        return path

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        painter.fillRect(self.rect(), QColor("#10151d"))

        scale, offset_x, offset_y = self._scene_transform()
        painter.translate(offset_x, offset_y)
        painter.scale(scale, scale)

        background_glow = QRadialGradient(300, 410, 390)
        background_glow.setColorAt(0.0, QColor("#1b2734"))
        background_glow.setColorAt(1.0, QColor("#10151d"))
        painter.fillRect(QRectF(0, 0, 600, 820), QBrush(background_glow))

        self._draw_vehicle(painter)
        self._draw_orientation_labels(painter)
        self._draw_speaker_markers(painter)
        painter.end()

    def _draw_vehicle(self, painter: QPainter) -> None:
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)

        shadow = QPainterPath()
        shadow.addRoundedRect(QRectF(132, 50, 350, 735), 116, 116)
        painter.setBrush(QColor(0, 0, 0, 125))
        painter.drawPath(shadow.translated(9, 15))

        body = QPainterPath()
        body.moveTo(300, 35)
        body.cubicTo(385, 35, 430, 67, 450, 139)
        body.cubicTo(474, 220, 486, 300, 486, 411)
        body.cubicTo(486, 536, 473, 633, 448, 704)
        body.cubicTo(427, 765, 385, 789, 300, 789)
        body.cubicTo(215, 789, 173, 765, 152, 704)
        body.cubicTo(127, 633, 114, 536, 114, 411)
        body.cubicTo(114, 300, 126, 220, 150, 139)
        body.cubicTo(170, 67, 215, 35, 300, 35)
        body.closeSubpath()

        body_gradient = QLinearGradient(105, 90, 500, 720)
        body_gradient.setColorAt(0.0, QColor("#647b91"))
        body_gradient.setColorAt(0.20, QColor("#34495e"))
        body_gradient.setColorAt(0.48, QColor("#263747"))
        body_gradient.setColorAt(0.76, QColor("#40566a"))
        body_gradient.setColorAt(1.0, QColor("#1c2a37"))
        painter.setBrush(QBrush(body_gradient))
        painter.setPen(QPen(QColor("#9aafc1"), 3))
        painter.drawPath(body)

        inner = QPainterPath()
        inner.moveTo(300, 55)
        inner.cubicTo(376, 55, 415, 83, 432, 151)
        inner.cubicTo(452, 231, 465, 309, 465, 411)
        inner.cubicTo(465, 526, 452, 626, 429, 692)
        inner.cubicTo(411, 744, 373, 765, 300, 765)
        inner.cubicTo(227, 765, 189, 744, 171, 692)
        inner.cubicTo(148, 626, 135, 526, 135, 411)
        inner.cubicTo(135, 309, 148, 231, 168, 151)
        inner.cubicTo(185, 83, 224, 55, 300, 55)
        inner.closeSubpath()
        inner_gradient = QLinearGradient(130, 120, 470, 710)
        inner_gradient.setColorAt(0.0, QColor("#536a7e"))
        inner_gradient.setColorAt(0.5, QColor("#2c4052"))
        inner_gradient.setColorAt(1.0, QColor("#263746"))
        painter.setBrush(QBrush(inner_gradient))
        painter.setPen(QPen(QColor("#172431"), 2))
        painter.drawPath(inner)

        # Wheel arches, tyres and machined rims.
        for x in (93, 507):
            for y in (222, 590):
                tyre = QRectF(x - 23, y - 69, 46, 138)
                painter.setBrush(QColor("#090d12"))
                painter.setPen(QPen(QColor("#66717c"), 3))
                painter.drawRoundedRect(tyre, 18, 18)
                rim = QRectF(x - 13, y - 49, 26, 98)
                painter.setBrush(QColor("#34424e"))
                painter.setPen(QPen(QColor("#a4b3bf"), 2))
                painter.drawRoundedRect(rim, 11, 11)
                painter.setPen(QPen(QColor("#91a1ae"), 2))
                for spoke_y in (-28, 0, 28):
                    painter.drawLine(QPointF(x - 7, y + spoke_y), QPointF(x + 7, y + spoke_y))

        # Hood and front fascia.
        hood = self._path((
            (202, 86), (398, 86), (424, 174), (411, 225),
            (189, 225), (176, 174),
        ))
        hood_gradient = QLinearGradient(180, 90, 420, 220)
        hood_gradient.setColorAt(0, QColor("#8297a9"))
        hood_gradient.setColorAt(0.5, QColor("#50677b"))
        hood_gradient.setColorAt(1, QColor("#344b5f"))
        painter.setBrush(QBrush(hood_gradient))
        painter.setPen(QPen(QColor("#a3b5c3"), 1.8))
        painter.drawPath(hood)
        painter.setPen(QPen(QColor("#9aafc0"), 2))
        painter.drawLine(QPointF(300, 105), QPointF(300, 208))
        painter.setPen(QPen(QColor("#172431"), 4))
        painter.drawLine(QPointF(245, 70), QPointF(355, 70))

        # Windshield.
        windshield = self._path((
            (190, 238), (410, 238), (389, 323), (211, 323),
        ))
        glass = QLinearGradient(190, 238, 410, 323)
        glass.setColorAt(0, QColor("#182b3b"))
        glass.setColorAt(0.45, QColor("#34536a"))
        glass.setColorAt(1, QColor("#101d2a"))
        painter.setBrush(QBrush(glass))
        painter.setPen(QPen(QColor("#a7bac8"), 3))
        painter.drawPath(windshield)
        painter.setPen(QPen(QColor(202, 220, 233, 85), 5))
        painter.drawLine(QPointF(218, 250), QPointF(382, 250))

        # Roof glass and cabin.
        roof = QPainterPath()
        roof.moveTo(202, 337)
        roof.cubicTo(218, 327, 382, 327, 398, 337)
        roof.lineTo(410, 548)
        roof.cubicTo(397, 566, 203, 566, 190, 548)
        roof.closeSubpath()
        roof_gradient = QLinearGradient(190, 330, 410, 560)
        roof_gradient.setColorAt(0, QColor("#243c50"))
        roof_gradient.setColorAt(0.45, QColor("#162b3c"))
        roof_gradient.setColorAt(1, QColor("#314c61"))
        painter.setBrush(QBrush(roof_gradient))
        painter.setPen(QPen(QColor("#9aafbf"), 3))
        painter.drawPath(roof)

        # Subtle panoramic roof panel.
        panel = QPainterPath()
        panel.moveTo(224, 350)
        panel.cubicTo(245, 340, 355, 340, 376, 350)
        panel.lineTo(382, 535)
        panel.cubicTo(360, 545, 240, 545, 218, 535)
        panel.closeSubpath()
        panel_gradient = QLinearGradient(220, 350, 380, 540)
        panel_gradient.setColorAt(0, QColor("#34536a"))
        panel_gradient.setColorAt(0.5, QColor("#20384d"))
        panel_gradient.setColorAt(1, QColor("#142638"))
        painter.setBrush(QBrush(panel_gradient))
        painter.setPen(QPen(QColor("#7890a3"), 1.5))
        painter.drawPath(panel)

        # Seat silhouettes, kept deliberately restrained.
        seat_brush = QColor("#263b4d")
        painter.setBrush(seat_brush)
        painter.setPen(QPen(QColor("#71889a"), 1.5))
        for x in (242, 358):
            painter.drawRoundedRect(QRectF(x - 27, 372, 54, 75), 16, 16)
            painter.drawRoundedRect(QRectF(x - 28, 451, 56, 76), 15, 15)
        painter.setPen(QPen(QColor("#8297a8"), 1.5))
        painter.drawLine(QPointF(300, 344), QPointF(300, 555))

        # Rear window and tailgate.
        rear_glass = self._path((
            (211, 580), (389, 580), (408, 665), (192, 665),
        ))
        rear_gradient = QLinearGradient(200, 580, 400, 665)
        rear_gradient.setColorAt(0, QColor("#152838"))
        rear_gradient.setColorAt(0.55, QColor("#304b60"))
        rear_gradient.setColorAt(1, QColor("#101d2a"))
        painter.setBrush(QBrush(rear_gradient))
        painter.setPen(QPen(QColor("#9aafbf"), 3))
        painter.drawPath(rear_glass)
        painter.setPen(QPen(QColor("#c0ccd5"), 2))
        painter.drawLine(QPointF(300, 590), QPointF(300, 653))

        tailgate = self._path((
            (183, 682), (417, 682), (400, 737), (200, 737),
        ))
        painter.setBrush(QColor("#34495b"))
        painter.setPen(QPen(QColor("#8196a7"), 2))
        painter.drawPath(tailgate)
        painter.setPen(QPen(QColor("#d3e0e9"), 3))
        painter.drawLine(QPointF(264, 713), QPointF(336, 713))

        # Side mirrors, door seams and light clusters.
        for side in (-1, 1):
            mirror = QPainterPath()
            mirror.moveTo(300 + side * 190, 240)
            mirror.cubicTo(300 + side * 235, 220, 300 + side * 252, 240, 300 + side * 245, 270)
            mirror.lineTo(300 + side * 205, 286)
            mirror.closeSubpath()
            painter.setBrush(QColor("#263b4c"))
            painter.setPen(QPen(QColor("#91a6b7"), 2))
            painter.drawPath(mirror)

            painter.setPen(QPen(QColor("#a4b6c4"), 1.5))
            painter.drawLine(QPointF(151 if side < 0 else 449, 365),
                             QPointF(170 if side < 0 else 430, 365))
            painter.drawLine(QPointF(150 if side < 0 else 450, 558),
                             QPointF(170 if side < 0 else 430, 558))

        for x in (195, 405):
            painter.setBrush(QColor("#d5e7f2"))
            painter.setPen(QPen(QColor("#f4f8fb"), 1))
            painter.drawRoundedRect(QRectF(x - 18, 103, 36, 12), 6, 6)
            painter.setBrush(QColor("#a83e45"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(QRectF(x - 19, 735, 38, 13), 6, 6)

        painter.restore()

    def _draw_orientation_labels(self, painter: QPainter) -> None:
        painter.save()
        painter.setPen(QColor("#8293a3"))
        font = QFont("Segoe UI", 9)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.drawText(QRectF(0, 8, 600, 22), Qt.AlignmentFlag.AlignHCenter, "ПЕРЕДНЯЯ ЧАСТЬ")
        painter.drawText(QRectF(0, 790, 600, 22), Qt.AlignmentFlag.AlignHCenter, "БАГАЖНИК")
        painter.restore()

    def _draw_speaker_markers(self, painter: QPainter) -> None:
        painter.save()
        font = QFont("Segoe UI", 9)
        font.setWeight(QFont.Weight.Bold)
        painter.setFont(font)
        for anchor in self._anchors:
            speaker_id = str(anchor["id"])
            x = float(anchor["x"]) * self._SCENE_WIDTH
            y = float(anchor["y"]) * self._SCENE_HEIGHT
            enabled = bool(anchor["enabled"])
            selected = speaker_id == self._selected_speaker_id
            hovered = speaker_id == self._hovered_speaker_id
            radius = 19 if selected or hovered else 16
            fill = QColor("#f2a94a") if selected else QColor("#28b8d5") if enabled else QColor("#667582")
            painter.setPen(QPen(QColor("#eaf5fb"), 2.5 if selected else 1.5))
            painter.setBrush(fill)
            painter.drawEllipse(QPointF(x, y), radius, radius)
            painter.setPen(QPen(QColor("#10202c"), 1))
            painter.drawText(
                QRectF(x - radius, y - 8, radius * 2, 16),
                Qt.AlignmentFlag.AlignCenter,
                str(anchor.get("label", "")),
            )
        painter.restore()

    def _marker_at(self, position: QPointF) -> str:
        scale, offset_x, offset_y = self._scene_transform()
        scene_x = (position.x() - offset_x) / scale
        scene_y = (position.y() - offset_y) / scale
        for anchor in reversed(self._anchors):
            x = float(anchor["x"]) * self._SCENE_WIDTH
            y = float(anchor["y"]) * self._SCENE_HEIGHT
            if (scene_x - x) ** 2 + (scene_y - y) ** 2 <= 25 ** 2:
                return str(anchor["id"])
        return ""

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            speaker_id = self._marker_at(event.position())
            if speaker_id:
                self.set_selected_speaker(speaker_id)
                self.speaker_selected.emit(speaker_id)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        hovered = self._marker_at(event.position())
        if hovered != self._hovered_speaker_id:
            self._hovered_speaker_id = hovered
            self.setCursor(
                Qt.CursorShape.PointingHandCursor if hovered else Qt.CursorShape.ArrowCursor
            )
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered_speaker_id = ""
        self.unsetCursor()
        self.update()
        super().leaveEvent(event)
