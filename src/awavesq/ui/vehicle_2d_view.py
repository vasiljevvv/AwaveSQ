"""Interactive 2.5D vehicle map for speaker placement.

The illustration is drawn with Qt vector paths and gradients. It has no model,
GPU, external asset, or Qt Quick runtime dependency.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtSvg import QSvgRenderer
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
        asset_path = Path(__file__).parent / "assets" / "vehicle_suv_top.svg"
        self._vehicle_renderer = QSvgRenderer(str(asset_path))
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
        """Render the approved donor-model projection; keep vector art as a load fallback."""
        if self._vehicle_renderer.isValid():
            self._vehicle_renderer.render(painter, QRectF(111, 70, 378, 680))
            return
        self._draw_vehicle_vector_fallback(painter)

    def _draw_vehicle_vector_fallback(self, painter: QPainter) -> None:
        """Draw a recognisable compact SUV plan view, not a generic oval shell."""
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)

        # Ground shadow and four tyres. Tyres sit partly under the fenders.
        shadow = QPainterPath()
        shadow.addRoundedRect(QRectF(127, 48, 346, 742), 74, 74)
        painter.setBrush(QColor(0, 0, 0, 135))
        painter.drawPath(shadow.translated(9, 13))

        for x in (132, 468):
            for y in (232, 610):
                tyre = QRectF(x - 25, y - 61, 50, 122)
                painter.setBrush(QColor("#080c11"))
                painter.setPen(QPen(QColor("#687786"), 2.5))
                painter.drawRoundedRect(tyre, 16, 16)
                rim = QRectF(x - 16, y - 47, 32, 94)
                painter.setBrush(QColor("#344553"))
                painter.setPen(QPen(QColor("#9aabb8"), 2))
                painter.drawRoundedRect(rim, 11, 11)
                painter.setPen(QPen(QColor("#718493"), 1.5))
                for dy in (-25, 0, 25):
                    painter.drawLine(QPointF(x - 9, y + dy), QPointF(x + 9, y + dy))

        # Squarer shoulder line, short overhangs and pronounced SUV wheel arches.
        body = QPainterPath()
        body.moveTo(300, 34)
        body.cubicTo(367, 34, 414, 48, 435, 91)
        body.cubicTo(450, 122, 458, 169, 464, 215)
        body.cubicTo(471, 274, 475, 330, 475, 411)
        body.cubicTo(475, 493, 471, 566, 464, 628)
        body.cubicTo(458, 681, 448, 729, 429, 758)
        body.cubicTo(408, 788, 365, 798, 300, 798)
        body.cubicTo(235, 798, 192, 788, 171, 758)
        body.cubicTo(152, 729, 142, 681, 136, 628)
        body.cubicTo(129, 566, 125, 493, 125, 411)
        body.cubicTo(125, 330, 129, 274, 136, 215)
        body.cubicTo(142, 169, 150, 122, 165, 91)
        body.cubicTo(186, 48, 233, 34, 300, 34)
        body.closeSubpath()

        body_gradient = QLinearGradient(115, 70, 485, 760)
        body_gradient.setColorAt(0.0, QColor("#71879a"))
        body_gradient.setColorAt(0.18, QColor("#42596d"))
        body_gradient.setColorAt(0.48, QColor("#263a4b"))
        body_gradient.setColorAt(0.78, QColor("#40576b"))
        body_gradient.setColorAt(1.0, QColor("#1c2b39"))
        painter.setBrush(QBrush(body_gradient))
        painter.setPen(QPen(QColor("#a8bac8"), 3))
        painter.drawPath(body)

        # Inner stamped body contour, leaving visible shoulders and side sills.
        inner = QPainterPath()
        inner.moveTo(300, 53)
        inner.cubicTo(361, 53, 405, 66, 421, 105)
        inner.cubicTo(439, 150, 448, 222, 451, 292)
        inner.lineTo(451, 536)
        inner.cubicTo(448, 640, 438, 710, 415, 752)
        inner.cubicTo(390, 775, 355, 781, 300, 781)
        inner.cubicTo(245, 781, 210, 775, 185, 752)
        inner.cubicTo(162, 710, 152, 640, 149, 536)
        inner.lineTo(149, 292)
        inner.cubicTo(152, 222, 161, 150, 179, 105)
        inner.cubicTo(195, 66, 239, 53, 300, 53)
        inner.closeSubpath()
        inner_gradient = QLinearGradient(140, 80, 460, 750)
        inner_gradient.setColorAt(0, QColor("#5a7185"))
        inner_gradient.setColorAt(0.52, QColor("#31485b"))
        inner_gradient.setColorAt(1, QColor("#263847"))
        painter.setBrush(QBrush(inner_gradient))
        painter.setPen(QPen(QColor("#1a2936"), 2))
        painter.drawPath(inner)

        # Front bumper, grille and headlamp assemblies.
        bumper = self._path(((205, 62), (395, 62), (411, 86), (189, 86)))
        painter.setBrush(QColor("#263746"))
        painter.setPen(QPen(QColor("#91a4b3"), 1.5))
        painter.drawPath(bumper)
        grille = QRectF(248, 68, 104, 8)
        painter.setBrush(QColor("#101a23"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(grille, 4, 4)
        for x in (177, 423):
            lamp = QPainterPath()
            lamp.moveTo(x - 15, 103)
            lamp.lineTo(x + 15, 103)
            lamp.lineTo(x + 21, 139)
            lamp.quadTo(x, 148, x - 21, 139)
            lamp.closeSubpath()
            painter.setBrush(QColor("#dceaf2"))
            painter.setPen(QPen(QColor("#f5fbff"), 1))
            painter.drawPath(lamp)
            painter.setPen(QPen(QColor("#8da4b5"), 2))
            painter.drawLine(QPointF(x - 11, 127), QPointF(x + 11, 127))

        # Hood: broad, slightly chamfered and separated from the windscreen.
        hood = self._path((
            (184, 100), (416, 100), (433, 211), (411, 246),
            (189, 246), (167, 211),
        ))
        hood_gradient = QLinearGradient(170, 100, 430, 245)
        hood_gradient.setColorAt(0, QColor("#8499aa"))
        hood_gradient.setColorAt(0.48, QColor("#526a7e"))
        hood_gradient.setColorAt(1, QColor("#344b5f"))
        painter.setBrush(QBrush(hood_gradient))
        painter.setPen(QPen(QColor("#a8bac8"), 2))
        painter.drawPath(hood)
        painter.setPen(QPen(QColor(205, 220, 231, 95), 2))
        painter.drawLine(QPointF(190, 118), QPointF(410, 118))
        painter.drawLine(QPointF(205, 225), QPointF(395, 225))
        painter.setPen(QPen(QColor("#263c4f"), 2))
        painter.drawLine(QPointF(300, 116), QPointF(300, 225))

        # Windscreen and A-pillars: clear transition from hood to passenger cabin.
        windscreen = self._path(((181, 259), (419, 259), (397, 337), (203, 337)))
        glass = QLinearGradient(180, 255, 420, 340)
        glass.setColorAt(0, QColor("#142635"))
        glass.setColorAt(0.5, QColor("#3b5a70"))
        glass.setColorAt(1, QColor("#142432"))
        painter.setBrush(QBrush(glass))
        painter.setPen(QPen(QColor("#b0c1cc"), 3))
        painter.drawPath(windscreen)
        painter.setPen(QPen(QColor(211, 226, 237, 110), 4))
        painter.drawLine(QPointF(205, 270), QPointF(395, 270))
        painter.setPen(QPen(QColor("#1b2c3a"), 4))
        painter.drawLine(QPointF(190, 257), QPointF(210, 337))
        painter.drawLine(QPointF(410, 257), QPointF(390, 337))

        # Passenger cell with visible side glazing and roof panel.
        cabin = QPainterPath()
        cabin.moveTo(203, 345)
        cabin.cubicTo(226, 333, 374, 333, 397, 345)
        cabin.lineTo(407, 548)
        cabin.cubicTo(393, 567, 207, 567, 193, 548)
        cabin.closeSubpath()
        cabin_gradient = QLinearGradient(190, 340, 410, 560)
        cabin_gradient.setColorAt(0, QColor("#1b3042"))
        cabin_gradient.setColorAt(0.5, QColor("#132839"))
        cabin_gradient.setColorAt(1, QColor("#2c465a"))
        painter.setBrush(QBrush(cabin_gradient))
        painter.setPen(QPen(QColor("#a0b3c1"), 3))
        painter.drawPath(cabin)

        # Side windows make the cabin read as a vehicle rather than a solid oval.
        for side in (-1, 1):
            side_window = self._path((
                (300 + side * 105, 359),
                (300 + side * 88, 371),
                (300 + side * 88, 522),
                (300 + side * 105, 540),
            ))
            painter.setBrush(QColor("#365268"))
            painter.setPen(QPen(QColor("#7f98aa"), 1.5))
            painter.drawPath(side_window)

        roof = QPainterPath()
        roof.moveTo(224, 357)
        roof.cubicTo(245, 346, 355, 346, 376, 357)
        roof.lineTo(382, 532)
        roof.cubicTo(360, 545, 240, 545, 218, 532)
        roof.closeSubpath()
        roof_gradient = QLinearGradient(220, 350, 380, 540)
        roof_gradient.setColorAt(0, QColor("#34536a"))
        roof_gradient.setColorAt(0.5, QColor("#20384d"))
        roof_gradient.setColorAt(1, QColor("#142638"))
        painter.setBrush(QBrush(roof_gradient))
        painter.setPen(QPen(QColor("#8299aa"), 1.8))
        painter.drawPath(roof)
        painter.setPen(QPen(QColor("#8fa5b5"), 1.5))
        painter.drawLine(QPointF(300, 352), QPointF(300, 550))

        # Two rows of seats, aligned within the passenger cell.
        painter.setBrush(QColor("#293f51"))
        painter.setPen(QPen(QColor("#71899b"), 1.5))
        for x in (252, 348):
            painter.drawRoundedRect(QRectF(x - 25, 382, 50, 66), 13, 13)
            painter.drawRoundedRect(QRectF(x - 26, 455, 52, 72), 13, 13)
        painter.setPen(QPen(QColor("#8ca1b1"), 1.2))
        painter.drawLine(QPointF(212, 448), QPointF(388, 448))

        # Rear quarter glass, hatch and rear bumper.
        rear_glass = self._path(((203, 579), (397, 579), (420, 680), (180, 680)))
        rear_gradient = QLinearGradient(180, 580, 420, 680)
        rear_gradient.setColorAt(0, QColor("#142635"))
        rear_gradient.setColorAt(0.55, QColor("#35536a"))
        rear_gradient.setColorAt(1, QColor("#142432"))
        painter.setBrush(QBrush(rear_gradient))
        painter.setPen(QPen(QColor("#a0b3c1"), 3))
        painter.drawPath(rear_glass)
        painter.setPen(QPen(QColor(210, 226, 238, 105), 3))
        painter.drawLine(QPointF(215, 592), QPointF(385, 592))
        painter.setPen(QPen(QColor("#7890a2"), 1.5))
        painter.drawLine(QPointF(300, 590), QPointF(300, 666))

        hatch = self._path(((171, 694), (429, 694), (411, 752), (189, 752)))
        painter.setBrush(QColor("#354b5d"))
        painter.setPen(QPen(QColor("#8197a8"), 2))
        painter.drawPath(hatch)
        painter.setPen(QPen(QColor("#c4d2dc"), 3))
        painter.drawLine(QPointF(266, 721), QPointF(334, 721))
        bumper_rear = QRectF(208, 763, 184, 10)
        painter.setBrush(QColor("#17232e"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(bumper_rear, 4, 4)
        for x in (184, 416):
            painter.setBrush(QColor("#b4474d"))
            painter.drawRoundedRect(QRectF(x - 17, 754, 34, 12), 5, 5)

        # Door seams, handles, side sills and mirrors.
        for side in (-1, 1):
            sx = 1 if side > 0 else -1
            painter.setPen(QPen(QColor("#91a5b4"), 1.6))
            painter.drawLine(QPointF(300 + sx * 150, 376), QPointF(300 + sx * 150, 548))
            painter.drawLine(QPointF(300 + sx * 145, 570), QPointF(300 + sx * 145, 690))
            painter.setPen(QPen(QColor("#b6c5cf"), 2))
            painter.drawLine(QPointF(300 + sx * 151, 430), QPointF(300 + sx * 166, 430))
            painter.drawLine(QPointF(300 + sx * 151, 624), QPointF(300 + sx * 166, 624))
            painter.setPen(QPen(QColor("#8298a9"), 2))
            painter.drawLine(QPointF(300 + sx * 166, 290), QPointF(300 + sx * 180, 320))

            mirror = QPainterPath()
            mirror.moveTo(300 + sx * 177, 270)
            mirror.cubicTo(300 + sx * 222, 246, 300 + sx * 246, 263, 300 + sx * 239, 292)
            mirror.lineTo(300 + sx * 207, 315)
            mirror.cubicTo(300 + sx * 191, 310, 300 + sx * 181, 294, 300 + sx * 177, 270)
            mirror.closeSubpath()
            painter.setBrush(QColor("#263b4c"))
            painter.setPen(QPen(QColor("#9aafbd"), 2))
            painter.drawPath(mirror)

        # Wheel-arch lips visually connect the tyres to the body sides.
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#9aafbd"), 3))
        for x in (132, 468):
            for y in (232, 610):
                painter.drawArc(QRectF(x - 31, y - 67, 62, 134),
                                70 * 16 if x < 300 else 110 * 16, 200 * 16)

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
