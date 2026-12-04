"""Generic presentation-only XY plots for phase and impulse-response data."""

from __future__ import annotations

from dataclasses import dataclass
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPaintEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget


@dataclass(frozen=True, slots=True)
class XYTrace:
    """Immutable samples for a plotted series; invalid samples create visible gaps."""

    label: str
    x_values: tuple[float, ...]
    y_values: tuple[float, ...]
    valid_mask: tuple[bool, ...]
    color: str = "#e3a34b"

    def __post_init__(self) -> None:
        x_values = tuple(float(value) for value in self.x_values)
        y_values = tuple(float(value) for value in self.y_values)
        valid = tuple(bool(value) for value in self.valid_mask)
        object.__setattr__(self, "x_values", x_values)
        object.__setattr__(self, "y_values", y_values)
        object.__setattr__(self, "valid_mask", valid)
        if len(x_values) < 2 or len(y_values) != len(x_values) or len(valid) != len(x_values):
            raise ValueError("XY trace arrays must have equal lengths of at least two points.")
        if not self.label.strip() or not QColor(self.color).isValid():
            raise ValueError("XY trace label and color must be valid.")
        previous = -math.inf
        for x_value, y_value, is_valid in zip(x_values, y_values, valid, strict=True):
            if not math.isfinite(x_value) or x_value <= previous:
                raise ValueError("XY trace x values must be finite and strictly increasing.")
            if is_valid and not math.isfinite(y_value):
                raise ValueError("Valid XY trace y values must be finite.")
            previous = x_value


class XYPlot(QWidget):
    """Minimal XY plot with explicit axes and no data processing."""

    def __init__(
        self,
        *,
        x_label: str,
        y_label: str,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        x_scale: str = "linear",
        x_ticks: tuple[tuple[float, str], ...] = (),
        y_ticks: tuple[tuple[float, str], ...] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if x_scale not in {"linear", "log"}:
            raise ValueError("x_scale must be 'linear' or 'log'.")
        self.x_label = x_label
        self.y_label = y_label
        self.x_scale = x_scale
        self.x_ticks = x_ticks
        self.y_ticks = y_ticks
        self._x_min, self._x_max = x_range
        self._y_min, self._y_max = y_range
        if self._x_max <= self._x_min or self._y_max <= self._y_min:
            raise ValueError("Plot ranges must be increasing.")
        if x_scale == "log" and self._x_min <= 0:
            raise ValueError("Logarithmic x range must be positive.")
        self._traces: tuple[XYTrace, ...] = ()
        self.setMinimumHeight(230)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    @property
    def traces(self) -> tuple[XYTrace, ...]:
        return self._traces

    @property
    def x_range(self) -> tuple[float, float]:
        return self._x_min, self._x_max

    @property
    def y_range(self) -> tuple[float, float]:
        return self._y_min, self._y_max

    def set_ranges(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        *,
        x_ticks: tuple[tuple[float, str], ...] | None = None,
        y_ticks: tuple[tuple[float, str], ...] | None = None,
    ) -> None:
        x_min, x_max = x_range
        y_min, y_max = y_range
        if not all(math.isfinite(value) for value in (x_min, x_max, y_min, y_max)):
            raise ValueError("Plot ranges must be finite.")
        if x_max <= x_min or y_max <= y_min or (self.x_scale == "log" and x_min <= 0):
            raise ValueError("Plot ranges must be increasing and compatible with the x scale.")
        self._x_min, self._x_max = x_min, x_max
        self._y_min, self._y_max = y_min, y_max
        if x_ticks is not None:
            self.x_ticks = x_ticks
        if y_ticks is not None:
            self.y_ticks = y_ticks
        self.update()

    def set_traces(self, traces: tuple[XYTrace, ...] | list[XYTrace]) -> None:
        self._traces = tuple(traces)
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(62.0, 18.0, max(1.0, self.width() - 82.0), max(1.0, self.height() - 62.0))

    def _x_position(self, value: float, rect: QRectF) -> float:
        if self.x_scale == "log":
            low, high, current = math.log10(self._x_min), math.log10(self._x_max), math.log10(value)
        else:
            low, high, current = self._x_min, self._x_max, value
        return rect.left() + (current - low) / (high - low) * rect.width()

    def _y_position(self, value: float, rect: QRectF) -> float:
        return rect.bottom() - (value - self._y_min) / (self._y_max - self._y_min) * rect.height()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#0d1420"))
        rect = self._plot_rect()
        painter.setPen(QPen(QColor("#26384f"), 1))
        for value, label in self.x_ticks:
            if self._x_min <= value <= self._x_max:
                x = self._x_position(value, rect)
                painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
                painter.setPen(QColor("#9aaabd"))
                painter.drawText(QRectF(x - 30, rect.bottom() + 7, 60, 18),
                                 Qt.AlignmentFlag.AlignHCenter, label)
                painter.setPen(QPen(QColor("#26384f"), 1))
        for value, label in self.y_ticks:
            if self._y_min <= value <= self._y_max:
                y = self._y_position(value, rect)
                painter.setPen(QPen(QColor("#425a75" if value == 0 else "#26384f"), 1))
                painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
                painter.setPen(QColor("#9aaabd"))
                painter.drawText(QRectF(3, y - 9, 48, 18),
                                 Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, label)
        painter.setPen(QColor("#9aaabd"))
        painter.drawText(QRectF(3, 0, 48, 16), Qt.AlignmentFlag.AlignRight, self.y_label)
        painter.drawText(QRectF(rect.left(), rect.bottom() + 29, rect.width(), 18),
                         Qt.AlignmentFlag.AlignHCenter, self.x_label)
        if not self._traces:
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Нет данных для отображения")
        else:
            painter.save()
            painter.setClipRect(rect)
            for trace in self._traces:
                path = QPainterPath()
                started = False
                for x_value, y_value, valid in zip(trace.x_values, trace.y_values, trace.valid_mask, strict=True):
                    if not valid or not (self._x_min <= x_value <= self._x_max):
                        started = False
                        continue
                    point = QPointF(self._x_position(x_value, rect), self._y_position(y_value, rect))
                    if started:
                        path.lineTo(point)
                    else:
                        path.moveTo(point)
                        started = True
                painter.setPen(QPen(QColor(trace.color), 1.8))
                painter.drawPath(path)
            painter.restore()
            x = 70.0
            for trace in self._traces:
                painter.setPen(QPen(QColor(trace.color), 2))
                painter.drawLine(QPointF(x, 11), QPointF(x + 18, 11))
                painter.setPen(QColor("#cbd6e4"))
                painter.drawText(QPointF(x + 24, 15), trace.label)
                x += max(110.0, painter.fontMetrics().horizontalAdvance(trace.label) + 52.0)
                if x > self.width() - 100:
                    break
        painter.end()
