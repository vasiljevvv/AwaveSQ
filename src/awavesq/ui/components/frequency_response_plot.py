"""Frequency-response plotting widget.

The widget only renders supplied trace data. It does not smooth, interpolate,
analyze or otherwise alter measurement values.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QMouseEvent, QPaintEvent, QPainter, QPainterPath, QPen, QWheelEvent
from PySide6.QtWidgets import QSizePolicy, QWidget


@dataclass(frozen=True, slots=True)
class FrequencyTrace:
    """Immutable presentation data for one already-processed measurement trace."""

    label: str
    frequency_hz: tuple[float, ...]
    level_db: tuple[float, ...]
    valid_mask: tuple[bool, ...]
    color: str = "#55b6f6"

    def __post_init__(self) -> None:
        frequencies = tuple(float(value) for value in self.frequency_hz)
        levels = tuple(float(value) for value in self.level_db)
        validity = tuple(bool(value) for value in self.valid_mask)
        object.__setattr__(self, "frequency_hz", frequencies)
        object.__setattr__(self, "level_db", levels)
        object.__setattr__(self, "valid_mask", validity)

        count = len(frequencies)
        if count < 2 or len(levels) != count or len(validity) != count:
            raise ValueError("Trace arrays must have equal lengths of at least two points.")
        previous = 0.0
        for frequency, level, valid in zip(frequencies, levels, validity, strict=True):
            if not math.isfinite(frequency) or frequency <= previous:
                raise ValueError("Trace frequencies must be finite, positive and increasing.")
            if valid and not math.isfinite(level):
                raise ValueError("Valid trace levels must be finite.")
            previous = frequency
        if not self.label.strip():
            raise ValueError("Trace label must not be empty.")
        if not QColor(self.color).isValid():
            raise ValueError("Trace color must be a valid Qt color.")


class FrequencyResponsePlot(QWidget):
    """Log-frequency / linear-level plot with gaps for invalid measurement bins."""

    _FREQUENCY_TICKS = (
        (20.0, "20"),
        (50.0, "50"),
        (100.0, "100"),
        (200.0, "200"),
        (500.0, "500"),
        (1_000.0, "1k"),
        (2_000.0, "2k"),
        (5_000.0, "5k"),
        (10_000.0, "10k"),
        (20_000.0, "20k"),
    )
    _LEVEL_TICKS = (-30, -20, -10, 0, 10, 20, 30)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._traces: tuple[FrequencyTrace, ...] = ()
        self._hidden_trace_labels: set[str] = set()
        self._legend_hit_boxes: list[tuple[QRectF, str]] = []
        self._frequency_min_hz = 20.0
        self._frequency_max_hz = 20_000.0
        self._level_min_db = -30.0
        self._level_max_db = 30.0
        self._cursor_position: QPointF | None = None
        self._pan_anchor: QPointF | None = None
        self._pan_ranges: tuple[float, float, float, float] | None = None
        self.setMinimumHeight(280)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("График амплитудно-частотной характеристики")
        self.setToolTip("Щелчок по легенде — показать/скрыть кривую; колесо — масштаб X; Shift + колесо — масштаб dB; средняя кнопка — перемещение; двойной щелчок — сброс.")

    @property
    def traces(self) -> tuple[FrequencyTrace, ...]:
        return self._traces

    @property
    def visible_traces(self) -> tuple[FrequencyTrace, ...]:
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
    def frequency_range_hz(self) -> tuple[float, float]:
        return self._frequency_min_hz, self._frequency_max_hz

    @property
    def level_range_db(self) -> tuple[float, float]:
        return self._level_min_db, self._level_max_db

    def set_traces(self, traces: Iterable[FrequencyTrace]) -> None:
        self._traces = tuple(traces)
        labels = {trace.label for trace in self._traces}
        self._hidden_trace_labels.intersection_update(labels)
        self.update()

    def set_frequency_range(self, minimum_hz: float, maximum_hz: float) -> None:
        if (
            not math.isfinite(minimum_hz)
            or not math.isfinite(maximum_hz)
            or minimum_hz <= 0
            or maximum_hz <= minimum_hz
        ):
            raise ValueError("Frequency range must be finite, positive and increasing.")
        self._frequency_min_hz = minimum_hz
        self._frequency_max_hz = maximum_hz
        self.update()

    def set_level_range(self, minimum_db: float, maximum_db: float) -> None:
        if (
            not math.isfinite(minimum_db)
            or not math.isfinite(maximum_db)
            or maximum_db <= minimum_db
        ):
            raise ValueError("Level range must be finite and increasing.")
        self._level_min_db = minimum_db
        self._level_max_db = maximum_db
        self.update()

    def autoscale_level(self, padding_db: float = 3.0) -> bool:
        """Fit the visible dB axis to valid trace samples without altering them."""
        if not math.isfinite(padding_db) or padding_db < 0:
            raise ValueError("Padding must be finite and non-negative.")
        values = [
            level
            for trace in self.visible_traces
            for frequency, level, valid in zip(
                trace.frequency_hz, trace.level_db, trace.valid_mask, strict=True
            )
            if valid and self._frequency_min_hz <= frequency <= self._frequency_max_hz
        ]
        if not values:
            return False
        minimum, maximum = min(values), max(values)
        span = maximum - minimum
        padding = max(padding_db, span * 0.08)
        if span < 1e-9:
            padding = max(padding, 1.0)
        self.set_level_range(minimum - padding, maximum + padding)
        return True

    def reset_view(self) -> None:
        self.set_frequency_range(20.0, 20_000.0)
        self.set_level_range(-30.0, 30.0)
        self._cursor_position = None

    def _plot_rect(self) -> QRectF:
        return QRectF(62.0, 18.0, max(1.0, self.width() - 82.0), max(1.0, self.height() - 62.0))

    def _frequency_ticks(self) -> tuple[tuple[float, str], ...]:
        values: list[float] = []
        first_decade = math.floor(math.log10(self._frequency_min_hz))
        last_decade = math.ceil(math.log10(self._frequency_max_hz))
        for decade in range(first_decade, last_decade + 1):
            scale = 10.0 ** decade
            values.extend(multiplier * scale for multiplier in (1.0, 2.0, 5.0))
        values = [
            value for value in values
            if self._frequency_min_hz <= value <= self._frequency_max_hz
        ]
        if not values:
            values = [self._frequency_min_hz, self._frequency_max_hz]
        return tuple(
            (value, f"{value / 1000:g}k" if value >= 1000 else f"{value:g}")
            for value in values
        )

    def _level_ticks(self) -> tuple[float, ...]:
        span = self._level_max_db - self._level_min_db
        raw_step = span / 6.0
        magnitude = 10.0 ** math.floor(math.log10(raw_step))
        normalized = raw_step / magnitude
        nice = 1.0 if normalized <= 1.0 else 2.0 if normalized <= 2.0 else 5.0 if normalized <= 5.0 else 10.0
        step = nice * magnitude
        first = math.ceil(self._level_min_db / step) * step
        values = []
        current = first
        while current <= self._level_max_db + step * 1e-9:
            values.append(current)
            current += step
        return tuple(values)

    def _frequency_x(self, frequency_hz: float, rect: QRectF) -> float:
        low = math.log10(self._frequency_min_hz)
        high = math.log10(self._frequency_max_hz)
        return rect.left() + (math.log10(frequency_hz) - low) / (high - low) * rect.width()

    def _level_y(self, level_db: float, rect: QRectF) -> float:
        return rect.bottom() - (
            (level_db - self._level_min_db)
            / (self._level_max_db - self._level_min_db)
            * rect.height()
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#0d1420"))
        rect = self._plot_rect()

        painter.setFont(self.font())
        painter.setPen(QPen(QColor("#26384f"), 1))
        for frequency, label in self._frequency_ticks():
            if self._frequency_min_hz <= frequency <= self._frequency_max_hz:
                x = self._frequency_x(frequency, rect)
                painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
                painter.setPen(QColor("#9aaabd"))
                painter.drawText(
                    QRectF(x - 22, rect.bottom() + 7, 44, 18),
                    Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                    label,
                )
                painter.setPen(QPen(QColor("#26384f"), 1))

        for level in self._level_ticks():
            if self._level_min_db <= level <= self._level_max_db:
                y = self._level_y(float(level), rect)
                grid_color = "#425a75" if level == 0 else "#26384f"
                painter.setPen(QPen(QColor(grid_color), 1))
                painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
                painter.setPen(QColor("#9aaabd"))
                painter.drawText(
                    QRectF(4, y - 9, 48, 18),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    str(level),
                )

        painter.setPen(QColor("#9aaabd"))
        painter.drawText(
            QRectF(4, 0, 48, 16),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            "dB",
        )
        painter.drawText(
            QRectF(rect.left(), rect.bottom() + 29, rect.width(), 18),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            "Частота, Гц",
        )

        if not self._traces:
            painter.setPen(QColor("#9aaabd"))
            painter.drawText(
                rect,
                Qt.AlignmentFlag.AlignCenter,
                "Нет измерений для отображения",
            )
            self._legend_hit_boxes = []
        elif not self.visible_traces:
            painter.setPen(QColor("#9aaabd"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Все кривые скрыты — включите их в легенде")
            self._draw_legend(painter)
        else:
            painter.save()
            painter.setClipRect(rect)
            for trace in self.visible_traces:
                path = QPainterPath()
                segment_started = False
                for frequency, level, valid in zip(
                    trace.frequency_hz, trace.level_db, trace.valid_mask, strict=True
                ):
                    if not valid or not (
                        self._frequency_min_hz <= frequency <= self._frequency_max_hz
                    ):
                        segment_started = False
                        continue
                    point = QPointF(
                        self._frequency_x(frequency, rect),
                        self._level_y(level, rect),
                    )
                    if segment_started:
                        path.lineTo(point)
                    else:
                        path.moveTo(point)
                        segment_started = True
                painter.setPen(QPen(QColor(trace.color), 1.8))
                painter.drawPath(path)
            painter.restore()
            self._draw_legend(painter)

        if self._cursor_position is not None and rect.contains(self._cursor_position):
            x = self._cursor_position.x()
            y = self._cursor_position.y()
            painter.setPen(QPen(QColor("#d6e2f0"), 1, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            log_min = math.log10(self._frequency_min_hz)
            log_max = math.log10(self._frequency_max_hz)
            frequency = 10 ** (
                log_min + (x - rect.left()) / rect.width() * (log_max - log_min)
            )
            level = self._level_max_db - (
                (y - rect.top()) / rect.height()
                * (self._level_max_db - self._level_min_db)
            )
            painter.setPen(QColor("#e6edf6"))
            painter.drawText(
                QRectF(rect.left() + 8, rect.top() + 6, rect.width() - 16, 18),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                f"{frequency:.1f} Hz   {level:.1f} dB",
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
            item_width = max(100.0, text_width + 52.0)
            self._legend_hit_boxes.append((QRectF(x, y, item_width, 16.0), trace.label))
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
            self._pan_ranges = (
                self._frequency_min_hz, self._frequency_max_hz,
                self._level_min_db, self._level_max_db,
            )
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._cursor_position = event.position()
        if self._pan_anchor is not None and self._pan_ranges is not None:
            rect = self._plot_rect()
            dx = event.position().x() - self._pan_anchor.x()
            dy = event.position().y() - self._pan_anchor.y()
            f_min, f_max, db_min, db_max = self._pan_ranges
            log_span = math.log10(f_max) - math.log10(f_min)
            log_shift = -dx / rect.width() * log_span
            db_span = db_max - db_min
            db_shift = dy / rect.height() * db_span
            self.set_frequency_range(10 ** (math.log10(f_min) + log_shift), 10 ** (math.log10(f_max) + log_shift))
            self.set_level_range(db_min + db_shift, db_max + db_shift)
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
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            fraction_y = (event.position().y() - rect.top()) / rect.height()
            anchor_db = self._level_max_db - fraction_y * (
                self._level_max_db - self._level_min_db
            )
            span_db = (self._level_max_db - self._level_min_db) * factor
            self.set_level_range(
                anchor_db - (1.0 - fraction_y) * span_db,
                anchor_db + fraction_y * span_db,
            )
            event.accept()
            return
        current_min = math.log10(self._frequency_min_hz)
        current_max = math.log10(self._frequency_max_hz)
        anchor_fraction = (event.position().x() - rect.left()) / rect.width()
        anchor_log = current_min + anchor_fraction * (current_max - current_min)
        new_span = (current_max - current_min) * factor
        new_span = min(math.log10(40_000.0 / 5.0), max(0.15, new_span))
        minimum = 10 ** (anchor_log - anchor_fraction * new_span)
        maximum = 10 ** (anchor_log + (1.0 - anchor_fraction) * new_span)
        if minimum < 5.0:
            maximum *= 5.0 / minimum
            minimum = 5.0
        if maximum > 40_000.0:
            minimum *= 40_000.0 / maximum
            maximum = 40_000.0
        self.set_frequency_range(minimum, maximum)
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.set_frequency_range(20.0, 20_000.0)
        self.set_level_range(-30.0, 30.0)
        self._cursor_position = None
        event.accept()
