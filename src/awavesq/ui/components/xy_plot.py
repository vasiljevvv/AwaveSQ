"""Generic presentation-only XY plots for phase and impulse-response data."""

from __future__ import annotations

from dataclasses import dataclass
import math

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QMouseEvent, QPaintEvent, QPainter, QPainterPath, QPen, QWheelEvent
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
        self._home_ranges = (x_range, y_range)
        self._cursor_position: QPointF | None = None
        self._pan_anchor: QPointF | None = None
        self._pan_ranges: tuple[float, float, float, float] | None = None
        if self._x_max <= self._x_min or self._y_max <= self._y_min:
            raise ValueError("Plot ranges must be increasing.")
        if x_scale == "log" and self._x_min <= 0:
            raise ValueError("Logarithmic x range must be positive.")
        self._traces: tuple[XYTrace, ...] = ()
        self._hidden_trace_labels: set[str] = set()
        self._legend_hit_boxes: list[tuple[QRectF, str]] = []
        self.setMinimumHeight(230)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip("Щелчок по легенде — показать/скрыть кривую; колесо — масштаб X; Shift + колесо — масштаб Y; средняя кнопка — перемещение; двойной щелчок — сброс.")

    @property
    def traces(self) -> tuple[XYTrace, ...]:
        return self._traces

    @property
    def visible_traces(self) -> tuple[XYTrace, ...]:
        return tuple(trace for trace in self._traces if trace.label not in self._hidden_trace_labels)

    def set_trace_visible(self, label: str, visible: bool) -> bool:
        if not any(trace.label == label for trace in self._traces):
            return False
        if visible:
            self._hidden_trace_labels.discard(label)
        else:
            self._hidden_trace_labels.add(label)
        self.update()
        return True

    @property
    def x_range(self) -> tuple[float, float]:
        return self._x_min, self._x_max

    @property
    def y_range(self) -> tuple[float, float]:
        return self._y_min, self._y_max

    def _build_x_ticks(self, minimum: float, maximum: float) -> tuple[tuple[float, str], ...]:
        if self.x_scale == "linear":
            values = [minimum + index * (maximum - minimum) / 5.0 for index in range(6)]
        else:
            values = []
            first_decade = math.floor(math.log10(minimum))
            last_decade = math.ceil(math.log10(maximum))
            for decade in range(first_decade, last_decade + 1):
                scale = 10.0 ** decade
                values.extend(multiplier * scale for multiplier in (1.0, 2.0, 5.0))
            values = [value for value in values if minimum <= value <= maximum]
            if not values:
                values = [minimum, maximum]
        labels = []
        for value in values:
            label = f"{value / 1000:g}k" if self.x_scale == "log" and value >= 1000 else f"{value:g}"
            labels.append((float(value), label))
        return tuple(labels)

    @staticmethod
    def _build_y_ticks(minimum: float, maximum: float) -> tuple[tuple[float, str], ...]:
        step = (maximum - minimum) / 4.0
        return tuple(
            (float(value), f"{value:.3g}")
            for value in (minimum + index * step for index in range(5))
        )

    def set_ranges(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        *,
        x_ticks: tuple[tuple[float, str], ...] | None = None,
        y_ticks: tuple[tuple[float, str], ...] | None = None,
        remember: bool = True,
    ) -> None:
        x_min, x_max = x_range
        y_min, y_max = y_range
        if not all(math.isfinite(value) for value in (x_min, x_max, y_min, y_max)):
            raise ValueError("Plot ranges must be finite.")
        if x_max <= x_min or y_max <= y_min or (self.x_scale == "log" and x_min <= 0):
            raise ValueError("Plot ranges must be increasing and compatible with the x scale.")
        self._x_min, self._x_max = x_min, x_max
        self._y_min, self._y_max = y_min, y_max
        self.x_ticks = x_ticks if x_ticks is not None else self._build_x_ticks(x_min, x_max)
        self.y_ticks = y_ticks if y_ticks is not None else self._build_y_ticks(y_min, y_max)
        if remember:
            self._home_ranges = (x_range, y_range)
        self.update()

    def reset_view(self) -> None:
        x_range, y_range = self._home_ranges
        self.set_ranges(x_range, y_range, remember=False)
        self._cursor_position = None

    def _value_at(self, position: QPointF, rect: QRectF) -> tuple[float, float]:
        fraction_x = min(1.0, max(0.0, (position.x() - rect.left()) / rect.width()))
        fraction_y = min(1.0, max(0.0, (position.y() - rect.top()) / rect.height()))
        if self.x_scale == "log":
            x_low, x_high = math.log10(self._x_min), math.log10(self._x_max)
            x_value = 10 ** (x_low + fraction_x * (x_high - x_low))
        else:
            x_value = self._x_min + fraction_x * (self._x_max - self._x_min)
        y_value = self._y_max - fraction_y * (self._y_max - self._y_min)
        return x_value, y_value

    def set_traces(self, traces: tuple[XYTrace, ...] | list[XYTrace]) -> None:
        self._traces = tuple(traces)
        labels = {trace.label for trace in self._traces}
        self._hidden_trace_labels.intersection_update(labels)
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
            self._legend_hit_boxes = []
        elif not self.visible_traces:
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Все кривые скрыты — включите их в легенде")
            self._draw_legend(painter)
        else:
            painter.save()
            painter.setClipRect(rect)
            for trace in self.visible_traces:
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
            self._draw_legend(painter)
        if self._cursor_position is not None and rect.contains(self._cursor_position):
            x, y = self._cursor_position.x(), self._cursor_position.y()
            painter.setPen(QPen(QColor("#d6e2f0"), 1, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            x_value, y_value = self._value_at(self._cursor_position, rect)
            x_text = f"{x_value:.1f} Hz" if self.x_scale == "log" else f"{x_value:.3f}"
            painter.setPen(QColor("#e6edf6"))
            painter.drawText(
                QRectF(rect.left() + 8, rect.top() + 6, rect.width() - 16, 18),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                f"{x_text}   {y_value:.2f}",
            )
        painter.end()

    def _draw_legend(self, painter: QPainter) -> None:
        self._legend_hit_boxes = []
        x = 70.0
        y = 4.0
        for trace in self._traces:
            visible = trace.label not in self._hidden_trace_labels
            color = QColor(trace.color)
            if not visible:
                color.setAlpha(85)
            text_width = painter.fontMetrics().horizontalAdvance(trace.label)
            painter.setPen(QPen(color, 2))
            painter.drawLine(QPointF(x, y + 7), QPointF(x + 18, y + 7))
            painter.setPen(QColor("#cbd6e4" if visible else "#65758a"))
            painter.drawText(QPointF(x + 24, y + 11), trace.label)
            item_width = max(110.0, text_width + 52.0)
            self._legend_hit_boxes.append((QRectF(x, y, item_width, 18.0), trace.label))
            x += item_width
            if x > self.width() - 100:
                break

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            for bounds, label in self._legend_hit_boxes:
                if bounds.contains(event.position()):
                    self.set_trace_visible(label, label in self._hidden_trace_labels)
                    event.accept()
                    return
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_anchor = event.position()
            self._pan_ranges = (self._x_min, self._x_max, self._y_min, self._y_max)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._cursor_position = event.position()
        if self._pan_anchor is not None and self._pan_ranges is not None:
            rect = self._plot_rect()
            dx = event.position().x() - self._pan_anchor.x()
            dy = event.position().y() - self._pan_anchor.y()
            x_min, x_max, y_min, y_max = self._pan_ranges
            if self.x_scale == "log":
                span = math.log10(x_max) - math.log10(x_min)
                shift = -dx / rect.width() * span
                x_range = (10 ** (math.log10(x_min) + shift), 10 ** (math.log10(x_max) + shift))
            else:
                span = x_max - x_min
                shift = -dx / rect.width() * span
                x_range = (x_min + shift, x_max + shift)
            y_shift = dy / rect.height() * (y_max - y_min)
            self.set_ranges(
                x_range,
                (y_min + y_shift, y_max + y_shift),
                remember=False,
            )
        self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_anchor = None
            self._pan_ranges = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self._cursor_position = None
        self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        rect = self._plot_rect()
        if not rect.contains(event.position()):
            event.ignore()
            return
        factor = 0.8 if event.angleDelta().y() > 0 else 1.25
        fraction_x = (event.position().x() - rect.left()) / rect.width()
        fraction_y = (event.position().y() - rect.top()) / rect.height()
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            anchor_y = self._y_max - fraction_y * (self._y_max - self._y_min)
            span = (self._y_max - self._y_min) * factor
            self.set_ranges(
                (self._x_min, self._x_max),
                (anchor_y - (1.0 - fraction_y) * span, anchor_y + fraction_y * span),
                remember=False,
            )
        else:
            if self.x_scale == "log":
                low, high = math.log10(self._x_min), math.log10(self._x_max)
                anchor = low + fraction_x * (high - low)
                span = (high - low) * factor
                x_range = (10 ** (anchor - fraction_x * span), 10 ** (anchor + (1.0 - fraction_x) * span))
            else:
                anchor = self._x_min + fraction_x * (self._x_max - self._x_min)
                span = (self._x_max - self._x_min) * factor
                x_range = (anchor - fraction_x * span, anchor + (1.0 - fraction_x) * span)
            self.set_ranges(x_range, (self._y_min, self._y_max), remember=False)
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.reset_view()
        event.accept()
