"""Project-creation wizard for vehicle speaker topology and acoustic targets."""
from __future__ import annotations

from uuid import uuid4

from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QColor, QPainter, QPen, QBrush
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from awavesq.domain.project import ProjectTargetCurve
from awavesq.domain.system_configuration import (
    AcousticCrossover, CrossoverAlignment, CrossoverKind, SpeakerPosition,
    SpeakerSide, SpeakerType, SystemConfiguration, VehicleSpeaker,
)


class VehicleLayout(QWidget):
    """Schematic vehicle plan with selectable speaker locations."""

    def __init__(self, selected_callback, parent=None):
        super().__init__(parent)
        self._selected_callback = selected_callback
        self.setMinimumHeight(250)
        self.setMinimumWidth(300)

    def paintEvent(self, event):
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#66809d"), 2))
        painter.setBrush(QBrush(QColor("#142238")))
        rect = self.rect().adjusted(55, 12, -55, -12)
        painter.drawRoundedRect(QRectF(rect), 48, 48)
        cabin = QRectF(rect.left() + 22, rect.top() + 48, rect.width() - 44, rect.height() - 96)
        painter.setBrush(QBrush(QColor("#1c3048")))
        painter.drawRoundedRect(cabin, 30, 30)
        painter.setPen(QPen(QColor("#7890aa"), 1))
        painter.drawLine(int(cabin.center().x()), int(cabin.top() + 8),
                         int(cabin.center().x()), int(cabin.bottom() - 8))
        points = {
            "Передние стойки": (cabin.left() + 18, cabin.top() + 18),
            "Передние двери": (cabin.left() + 8, cabin.center().y() - 5),
            "Задние двери": (cabin.right() - 8, cabin.center().y() + 28),
            "Сабвуфер": (cabin.center().x(), cabin.bottom() - 15),
        }
        painter.setPen(QPen(QColor("#9db2c9"), 1))
        painter.setBrush(QBrush(QColor("#2b83bd")))
        for label, (x, y) in points.items():
            painter.drawEllipse(int(x - 7), int(y - 7), 14, 14)
            painter.drawText(int(x - 65), int(y - 15), 130, 16,
                             Qt.AlignmentFlag.AlignHCenter, label)
        painter.setPen(QColor("#9aaabd"))
        painter.drawText(self.rect().adjusted(0, 0, 0, -2),
                         Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter,
                         "Схематичное расположение динамиков · вид сверху")


class SpeakerRow:
    def __init__(self, position, side, label, allowed_types, default_type, channel):
        self.position = position
        self.side = side
        self.label = label
        self.enabled = QCheckBox(label)
        self.enabled.setChecked(position is SpeakerPosition.FRONT_PILLAR or position is SpeakerPosition.FRONT_DOOR)
        self.speaker_type = QComboBox()
        self._types = tuple(allowed_types)
        for item in self._types:
            self.speaker_type.addItem({
                SpeakerType.FULLRANGE: "Широкополосный",
                SpeakerType.TWEETER: "Твитер",
                SpeakerType.MIDBASS: "Мидбас",
                SpeakerType.COAXIAL: "Коаксиал",
                SpeakerType.SUBWOOFER: "Сабвуфер",
            }[item], item)
        self.speaker_type.setCurrentIndex(self._types.index(default_type))
        self.channel1 = QSpinBox()
        self.channel1.setRange(1, 32)
        self.channel1.setValue(channel)
        self.channel2 = QSpinBox()
        self.channel2.setRange(1, 32)
        self.channel2.setValue(min(32, channel + 1))
        self.hpf_enabled = QCheckBox("HPF")
        self.hpf_enabled.setChecked(False)
        self.hpf = QDoubleSpinBox()
        self.hpf.setRange(10, 30000)
        self.hpf.setDecimals(1)
        self.hpf.setValue(70 if position is SpeakerPosition.TRUNK else 400)
        self.hpf.setSuffix(" Hz")
        self.hpf_alignment = self._alignment_combo()
        self.hpf_slope = self._slope_combo()
        self.lpf_enabled = QCheckBox("LPF")
        self.lpf_enabled.setChecked(False)
        self.lpf = QDoubleSpinBox()
        self.lpf.setRange(10, 30000)
        self.lpf.setDecimals(1)
        self.lpf.setValue(70 if position is SpeakerPosition.TRUNK else 400)
        self.lpf.setSuffix(" Hz")
        self.lpf_alignment = self._alignment_combo()
        self.lpf_slope = self._slope_combo()
        self.enabled.toggled.connect(self._sync)
        self.speaker_type.currentIndexChanged.connect(self._sync)
        self._sync()

    @staticmethod
    def _alignment_combo():
        combo = QComboBox()
        for value, label in (
            (CrossoverAlignment.LINKWITZ_RILEY, "Linkwitz–Riley"),
            (CrossoverAlignment.BUTTERWORTH, "Butterworth"),
            (CrossoverAlignment.BESSEL, "Bessel"),
        ):
            combo.addItem(label, value)
        return combo

    @staticmethod
    def _slope_combo():
        combo = QComboBox()
        for value in (6, 12, 18, 24, 30, 36, 42, 48):
            combo.addItem(f"{value} dB/oct", value)
        return combo

    def _sync(self):
        active = self.enabled.isChecked()
        sub = self.speaker_type.currentData() is SpeakerType.SUBWOOFER
        self.speaker_type.setEnabled(active)
        self.channel1.setEnabled(active)
        self.channel2.setVisible(sub)
        self.channel2.setEnabled(active and sub)
        for widget in (self.hpf_enabled, self.lpf_enabled):
            widget.setEnabled(active)
        self.hpf.setEnabled(active and self.hpf_enabled.isChecked())
        self.hpf_alignment.setEnabled(active and self.hpf_enabled.isChecked())
        self.hpf_slope.setEnabled(active and self.hpf_enabled.isChecked())
        self.lpf.setEnabled(active and self.lpf_enabled.isChecked())
        self.lpf_alignment.setEnabled(active and self.lpf_enabled.isChecked())
        self.lpf_slope.setEnabled(active and self.lpf_enabled.isChecked())

    def build(self):
        if not self.enabled.isChecked():
            return None
        kind = self.speaker_type.currentData()
        channels = (self.channel1.value(),)
        if kind is SpeakerType.SUBWOOFER and self.channel2.isEnabled():
            channels = (self.channel1.value(), self.channel2.value())

        def crossover(enabled, crossover_kind, frequency, alignment, slope):
            if not enabled.isChecked():
                return None
            return AcousticCrossover(
                crossover_kind, frequency.value(), alignment.currentData(), slope.currentData()
            )

        return VehicleSpeaker(
            speaker_id=str(uuid4()), name=self.label, position=self.position, side=self.side,
            speaker_type=kind, dsp_channel_ids=channels,
            acoustic_hpf=crossover(self.hpf_enabled, CrossoverKind.HIGH_PASS,
                                   self.hpf, self.hpf_alignment, self.hpf_slope),
            acoustic_lpf=crossover(self.lpf_enabled, CrossoverKind.LOW_PASS,
                                   self.lpf, self.lpf_alignment, self.lpf_slope),
        )


class SystemConfigurationDialog(QDialog):
    """Collect DSP channel count, speaker map, acoustic crossovers and target."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Конфигурация автомобильной аудиосистемы")
        self.resize(1120, 760)
        self.configuration = None
        self.target_curve = None
        root = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Количество каналов DSP:"))
        self.channel_count = QSpinBox()
        self.channel_count.setRange(1, 32)
        self.channel_count.setValue(8)
        top.addWidget(self.channel_count)
        top.addStretch(1)
        root.addLayout(top)
        self.vehicle = VehicleLayout(self._select_position)
        root.addWidget(self.vehicle)
        root.addWidget(QLabel(
            "Отметьте используемые динамики, назначьте выходы DSP. "
            "HPF и LPF ниже описывают акустические границы, а не цифровые фильтры."
        ))
        self.rows = []
        table = QTableWidget(0, 11)
        table.setHorizontalHeaderLabels([
            "Динамик / вкл.", "Тип", "DSP 1", "DSP 2 (саб)", "HPF", "Частота",
            "Тип HPF", "Склон HPF", "LPF", "Частота", "Тип LPF / склон",
        ])
        table.verticalHeader().setVisible(False)
        table.setAlternatingRowColors(True)
        definitions = [
            (SpeakerPosition.FRONT_PILLAR, SpeakerSide.LEFT, "Стойка левая",
             (SpeakerType.FULLRANGE, SpeakerType.TWEETER), SpeakerType.FULLRANGE, 1),
            (SpeakerPosition.FRONT_PILLAR, SpeakerSide.RIGHT, "Стойка правая",
             (SpeakerType.FULLRANGE, SpeakerType.TWEETER), SpeakerType.FULLRANGE, 2),
            (SpeakerPosition.FRONT_DOOR, SpeakerSide.LEFT, "Дверь передняя левая",
             (SpeakerType.MIDBASS, SpeakerType.COAXIAL), SpeakerType.MIDBASS, 3),
            (SpeakerPosition.FRONT_DOOR, SpeakerSide.RIGHT, "Дверь передняя правая",
             (SpeakerType.MIDBASS, SpeakerType.COAXIAL), SpeakerType.MIDBASS, 4),
            (SpeakerPosition.REAR_DOOR, SpeakerSide.LEFT, "Дверь задняя левая",
             (SpeakerType.MIDBASS, SpeakerType.COAXIAL), SpeakerType.MIDBASS, 5),
            (SpeakerPosition.REAR_DOOR, SpeakerSide.RIGHT, "Дверь задняя правая",
             (SpeakerType.MIDBASS, SpeakerType.COAXIAL), SpeakerType.MIDBASS, 6),
            (SpeakerPosition.TRUNK, SpeakerSide.CENTER, "Сабвуфер",
             (SpeakerType.SUBWOOFER,), SpeakerType.SUBWOOFER, 7),
        ]
        for definition in definitions:
            row = SpeakerRow(*definition)
            self.rows.append(row)
            index = table.rowCount()
            table.insertRow(index)
            widgets = [
                row.enabled, row.speaker_type, row.channel1, row.channel2,
                row.hpf_enabled, row.hpf, row.hpf_alignment, row.hpf_slope,
                row.lpf_enabled, row.lpf, row.lpf_alignment,
            ]
            for column, widget in enumerate(widgets):
                table.setCellWidget(index, column, widget)
            # LPF slope remains independently editable in the speaker inspector.
            row.lpf_slope.setParent(self)
            row.lpf_slope.hide()
        table.setMinimumHeight(300)
        table.resizeColumnsToContents()
        root.addWidget(table, 1)
        curve_form = QFormLayout()
        self.curve_name = QLineEdit("Моя целевая кривая")
        self.curve_points = QLineEdit("20:17, 40:12, 70:8, 100:5, 200:3, 500:1, 1000:0, 5000:0, 10000:1, 20000:2")
        self.curve_points.setToolTip("Частота в Гц : уровень в дБ, пары через запятую. Введите свои значения.")
        curve_form.addRow("Название целевой кривой:", self.curve_name)
        curve_form.addRow("Точки (Гц:дБ):", self.curve_points)
        root.addLayout(curve_form)
        note = QLabel(
            "Целевая кривая создаётся явно из введённых точек. Она не подменяется "
            "непроверенным заводским пресетом."
        )
        note.setWordWrap(True)
        root.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel |
                                   QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self._table = table

    def _select_position(self, position):
        del position

    def _accept(self):
        try:
            if not self.curve_name.text().strip():
                raise ValueError("Укажите название целевой кривой.")
            points = []
            for token in self.curve_points.text().split(","):
                frequency, level = token.strip().split(":")
                points.append((float(frequency), float(level)))
            points.sort(key=lambda point: point[0])
            curve = ProjectTargetCurve(
                target_curve_id=str(uuid4()),
                name=self.curve_name.text().strip(),
                frequencies_hz=tuple(point[0] for point in points),
                levels_db=tuple(point[1] for point in points),
            )
            speakers = tuple(item for row in self.rows if (item := row.build()) is not None)
            config = SystemConfiguration(
                dsp_channel_count=self.channel_count.value(),
                speakers=speakers,
                target_curve_id=curve.target_curve_id,
            )
        except (ValueError, TypeError) as error:
            QMessageBox.warning(self, "Проверьте конфигурацию", str(error))
            return
        self.configuration = config
        self.target_curve = curve
        self.accept()
