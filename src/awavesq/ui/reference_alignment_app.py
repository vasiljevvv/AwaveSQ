"""Dedicated guided desktop application for automatic car-audio alignment."""
from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass
import csv
import json
import math
from pathlib import Path
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSettings, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from awavesq.application.use_cases.audio_devices import OpenMeasurementAudioSession
from awavesq.application.use_cases.reference_alignment import (
    AnalyzeReferenceAlignment,
    ReferenceAlignmentResult,
)
from awavesq.application.use_cases.sweep import CreateSweepStimulus
from awavesq.application.use_cases.sweep_acquisition import (
    AnalyzeAcquiredSweep,
    RunSweepAcquisition,
)
from awavesq.core.sweep import SweepAnalysis
from awavesq.domain.measurement import SweepSettings
from awavesq.ui.components.xy_plot import XYPlot, XYTrace
from awavesq.ui.theme import apply_dark_theme


_TIMING_REFERENCE_ID = "right_cdt"
_BLOCK_SIZE = 1024
_SAMPLE_RATE = 48_000


@dataclass(frozen=True, slots=True)
class AlignmentSpeaker:
    speaker_id: str
    name: str
    low_hz: float
    high_hz: float
    phase_reference_id: str
    current_delay_ms: float = 0.0
    current_phase_deg: float = 0.0

    def __post_init__(self) -> None:
        if not self.speaker_id.strip() or not self.name.strip() or not self.phase_reference_id.strip():
            raise ValueError("Speaker identity and phase reference must not be empty.")
        if not all(math.isfinite(value) for value in (
            self.low_hz, self.high_hz, self.current_delay_ms, self.current_phase_deg
        )):
            raise ValueError("Speaker setup values must be finite.")
        if not 0.0 < self.low_hz < self.high_hz <= 20_000.0:
            raise ValueError("Speaker alignment band must be ordered within 0..20 kHz.")
        if not 0.0 <= self.current_delay_ms <= 15.0:
            raise ValueError("Current A10D delay must be in the range 0..15 ms.")
        if (
            not 0.0 <= self.current_phase_deg <= 360.0
            or not math.isclose(self.current_phase_deg / 6.0, round(self.current_phase_deg / 6.0), abs_tol=1e-8)
        ):
            raise ValueError("Current A10D phase rotation must use 6-degree steps.")


class _WorkerSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)
    status = Signal(str)


class _FunctionWorker(QRunnable):
    def __init__(self, function) -> None:
        super().__init__()
        self._function = function
        self.signals = _WorkerSignals()

    def run(self) -> None:
        try:
            result = self._function(self.signals.status.emit)
        except CancelledError:
            self.signals.failed.emit("Измерение отменено.")
        except Exception as exc:
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.signals.finished.emit(result)


class _SpeakerDialog(QDialog):
    def __init__(
        self,
        phase_references: tuple[tuple[str, str], ...],
        *,
        speaker: AlignmentSpeaker | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Параметры динамика")
        self.setMinimumWidth(390)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit(speaker.name if speaker else "")
        self.name.setPlaceholderText("Например, R6 передняя левая")
        self.low = QDoubleSpinBox()
        self.low.setRange(10.0, 19_000.0)
        self.low.setDecimals(1)
        self.low.setSuffix(" Гц")
        self.low.setValue(speaker.low_hz if speaker else 70.0)
        self.high = QDoubleSpinBox()
        self.high.setRange(11.0, 20_000.0)
        self.high.setDecimals(1)
        self.high.setSuffix(" Гц")
        self.high.setValue(speaker.high_hz if speaker else 400.0)
        self.parent_combo = QComboBox()
        for speaker_id, label in phase_references:
            self.parent_combo.addItem(label, speaker_id)
        if speaker is not None:
            index = self.parent_combo.findData(speaker.phase_reference_id)
            if index >= 0:
                self.parent_combo.setCurrentIndex(index)
        self.current_delay = QDoubleSpinBox()
        self.current_delay.setRange(0.0, 15.0)
        self.current_delay.setDecimals(3)
        self.current_delay.setSingleStep(0.1)
        self.current_delay.setSuffix(" мс")
        self.current_delay.setValue(speaker.current_delay_ms if speaker else 0.0)
        self.current_phase = QSpinBox()
        self.current_phase.setRange(0, 360)
        self.current_phase.setSingleStep(6)
        self.current_phase.setSuffix("°")
        self.current_phase.setValue(int(speaker.current_phase_deg) if speaker else 0)
        form.addRow("Название", self.name)
        form.addRow("Полоса согласования — от", self.low)
        form.addRow("Полоса согласования — до", self.high)
        form.addRow("Фазовый ориентир", self.parent_combo)
        form.addRow("Текущая задержка DSP", self.current_delay)
        form.addRow("Текущий доворот фазы", self.current_phase)
        layout.addLayout(form)
        hint = QLabel(
            "Полоса должна находиться в области акустического перекрытия с выбранным "
            "фазовым ориентиром. Для сабвуфера обычно выбирают мидбас как ориентир, "
            "а правый CDT остаётся общей временной опорой."
        )
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        layout.addWidget(hint)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def value(self, speaker_id: str | None = None) -> AlignmentSpeaker:
        name = self.name.text().strip()
        if not name:
            raise ValueError("Укажите название динамика.")
        if self.high.value() <= self.low.value():
            raise ValueError("Верхняя частота должна быть выше нижней.")
        phase = float(self.current_phase.value())
        return AlignmentSpeaker(
            speaker_id=speaker_id or str(uuid4()),
            name=name,
            low_hz=self.low.value(),
            high_hz=self.high.value(),
            phase_reference_id=str(self.parent_combo.currentData()),
            current_delay_ms=self.current_delay.value(),
            current_phase_deg=phase,
        )


class ReferenceAlignmentWindow(QMainWindow):
    """Single-purpose measurement workflow: right CDT timing reference, left test path."""

    def __init__(
        self,
        microphone_port,
        audio_output_port,
    ) -> None:
        super().__init__()
        self._microphone_port = microphone_port
        self._audio_output_port = audio_output_port
        self._microphones = ()
        self._outputs = ()
        self._speakers: list[AlignmentSpeaker] = []
        self._analyses: dict[str, SweepAnalysis] = {}
        self._session_id = str(uuid4())
        self._reference_delay = 0.0
        self._reference_phase = 0.0
        self._result: ReferenceAlignmentResult | None = None
        self._busy = False
        self._pool = QThreadPool.globalInstance()
        self._settings = QSettings("AwaveSQ", "AwaveAlign")

        self.setWindowTitle("Awave Align — фазовое и временное выравнивание")
        self.setMinimumSize(1180, 760)
        self.resize(1440, 900)
        self._build_ui()
        apply_dark_theme(self)
        self._restore_profile()
        self.microphone_combo.currentIndexChanged.connect(self._save_profile)
        self.output_combo.currentIndexChanged.connect(self._save_profile)
        self.reference_delay_spin.valueChanged.connect(self._save_profile)
        self.reference_phase_spin.valueChanged.connect(self._save_profile)
        self.sweep_level_spin.valueChanged.connect(self._save_profile)
        self._refresh_devices()

    def closeEvent(self, event) -> None:
        if self._busy:
            QMessageBox.information(
                self,
                "Измерение выполняется",
                "Дождитесь завершения текущего аудиозахвата перед закрытием программы.",
            )
            event.ignore()
            return
        self._save_profile()
        event.accept()

    def _restore_profile(self) -> None:
        self.reference_delay_spin.setValue(
            float(self._settings.value("reference_delay_ms", 0.0))
        )
        self.reference_phase_spin.setValue(
            int(float(self._settings.value("reference_phase_deg", 0)))
        )
        self.sweep_level_spin.setValue(
            float(self._settings.value("sweep_level_dbfs", -18.0))
        )
        try:
            records = json.loads(str(self._settings.value("speakers_json", "[]")))
            if not isinstance(records, list):
                raise ValueError("speaker profile must be a list")
            restored = []
            for item in records:
                if not isinstance(item, dict):
                    raise ValueError("speaker profile entry must be an object")
                restored.append(
                    AlignmentSpeaker(
                        speaker_id=str(item["speaker_id"]),
                        name=str(item["name"]),
                        low_hz=float(item["low_hz"]),
                        high_hz=float(item["high_hz"]),
                        phase_reference_id=str(item["phase_reference_id"]),
                        current_delay_ms=float(item.get("current_delay_ms", 0.0)),
                        current_phase_deg=float(item.get("current_phase_deg", 0.0)),
                    )
                )
            self._speakers = restored
            self._refresh_speaker_table()
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self._speakers = []
            self.status_label.setText(f"Профиль динамиков не загружен: {exc}")

    def _save_profile(self, *_args) -> None:
        records = [
            {
                "speaker_id": speaker.speaker_id,
                "name": speaker.name,
                "low_hz": speaker.low_hz,
                "high_hz": speaker.high_hz,
                "phase_reference_id": speaker.phase_reference_id,
                "current_delay_ms": speaker.current_delay_ms,
                "current_phase_deg": speaker.current_phase_deg,
            }
            for speaker in self._speakers
        ]
        self._settings.setValue("speakers_json", json.dumps(records, ensure_ascii=False))
        self._settings.setValue("reference_delay_ms", self.reference_delay_spin.value())
        self._settings.setValue("reference_phase_deg", self.reference_phase_spin.value())
        self._settings.setValue("sweep_level_dbfs", self.sweep_level_spin.value())
        microphone_id = self.microphone_combo.currentData()
        output_id = self.output_combo.currentData()
        if microphone_id is not None:
            self._settings.setValue("microphone_id", str(microphone_id))
        if output_id is not None:
            self._settings.setValue("output_id", str(output_id))
        self._settings.sync()

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("alignmentRoot")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(12)

        header = QHBoxLayout()
        brand = QVBoxLayout()
        title = QLabel("AWAVE ALIGN")
        title.setObjectName("appTitle")
        subtitle = QLabel("Автоматическое временное и фазовое согласование")
        subtitle.setObjectName("muted")
        brand.addWidget(title)
        brand.addWidget(subtitle)
        header.addLayout(brand)
        header.addStretch(1)
        self.session_label = QLabel("Сессия · новая")
        self.session_label.setObjectName("statusPill")
        header.addWidget(self.session_label)
        self.new_session_button = QPushButton("Новая серия")
        self.new_session_button.clicked.connect(self._new_session)
        header.addWidget(self.new_session_button)
        root.addLayout(header)

        self.route_banner = QLabel(
            "AUX R → правый CDT (постоянная временная опора)     ·     "
            "AUX L → только выбранный динамик     ·     "
            "не меняйте задержки/фазу DSP в ходе серии"
        )
        self.route_banner.setObjectName("routeBanner")
        self.route_banner.setWordWrap(True)
        root.addWidget(self.route_banner)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        equipment = QGroupBox("Оборудование")
        equipment_layout = QFormLayout(equipment)
        self.microphone_combo = QComboBox()
        self.microphone_combo.setMinimumWidth(280)
        self.output_combo = QComboBox()
        self.output_combo.setMinimumWidth(280)
        self.sweep_level_spin = QDoubleSpinBox()
        self.sweep_level_spin.setRange(-40.0, -1.0)
        self.sweep_level_spin.setDecimals(1)
        self.sweep_level_spin.setSingleStep(1.0)
        self.sweep_level_spin.setSuffix(" dBFS")
        self.sweep_level_spin.setValue(-18.0)
        self.refresh_button = QPushButton("Обновить устройства")
        self.refresh_button.clicked.connect(self._refresh_devices)
        self.sample_rate_label = QLabel("48 000 Гц · стереовыход")
        equipment_layout.addRow("USB-микрофон", self.microphone_combo)
        equipment_layout.addRow("Выход AUX", self.output_combo)
        equipment_layout.addRow("Уровень Sweep", self.sweep_level_spin)
        equipment_layout.addRow("Формат", self.sample_rate_label)
        equipment_layout.addRow(self.refresh_button)
        left_layout.addWidget(equipment)

        reference = QGroupBox("Временная опора")
        reference_layout = QVBoxLayout(reference)
        ref_title = QLabel("ПРАВЫЙ CDT  ·  DSP R  ·  AUX R")
        ref_title.setObjectName("referenceTitle")
        reference_layout.addWidget(ref_title)
        ref_hint = QLabel(
            "Измеряется первым. Во всех последующих измерениях правый CDT "
            "воспроизводит акустические временные маркеры. Введите фактические "
            "текущие значения DSP; после измерения они будут заблокированы."
        )
        ref_hint.setWordWrap(True)
        ref_hint.setObjectName("muted")
        reference_layout.addWidget(ref_hint)
        ref_form = QFormLayout()
        self.reference_delay_spin = QDoubleSpinBox()
        self.reference_delay_spin.setRange(0.0, 15.0)
        self.reference_delay_spin.setDecimals(3)
        self.reference_delay_spin.setSuffix(" мс")
        self.reference_phase_spin = QSpinBox()
        self.reference_phase_spin.setRange(0, 360)
        self.reference_phase_spin.setSingleStep(6)
        self.reference_phase_spin.setSuffix("°")
        ref_form.addRow("Текущая задержка", self.reference_delay_spin)
        ref_form.addRow("Текущий доворот", self.reference_phase_spin)
        reference_layout.addLayout(ref_form)
        self.measure_reference_button = QPushButton("1 · Измерить правый CDT")
        self.measure_reference_button.setObjectName("primaryButton")
        self.measure_reference_button.clicked.connect(self._measure_reference)
        reference_layout.addWidget(self.measure_reference_button)
        self.reference_status = QLabel("Ожидает измерения")
        self.reference_status.setObjectName("muted")
        reference_layout.addWidget(self.reference_status)
        left_layout.addWidget(reference)

        speaker_group = QGroupBox("Измеряемые динамики")
        speaker_layout = QVBoxLayout(speaker_group)
        self.speaker_table = QTableWidget(0, 7)
        self.speaker_table.setHorizontalHeaderLabels(
            ("Динамик", "Полоса", "Фазовый ориентир", "Измерение", "Задержка", "Фаза", "Ошибка")
        )
        self.speaker_table.verticalHeader().setVisible(False)
        self.speaker_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.speaker_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.speaker_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.speaker_table.setAlternatingRowColors(True)
        self.speaker_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column, width in ((1, 90), (2, 110), (3, 80), (4, 80), (5, 65), (6, 70)):
            self.speaker_table.setColumnWidth(column, width)
        self.speaker_table.itemSelectionChanged.connect(self._update_phase_plot)
        speaker_layout.addWidget(self.speaker_table, 1)
        speaker_buttons = QHBoxLayout()
        self.add_speaker_button = QPushButton("Добавить")
        self.edit_speaker_button = QPushButton("Изменить")
        self.remove_speaker_button = QPushButton("Удалить")
        self.load_preset_button = QPushButton("Схема UNI-S")
        self.add_speaker_button.clicked.connect(self._add_speaker)
        self.edit_speaker_button.clicked.connect(self._edit_speaker)
        self.remove_speaker_button.clicked.connect(self._remove_speaker)
        self.load_preset_button.clicked.connect(self._load_uni_s_preset)
        speaker_buttons.addWidget(self.add_speaker_button)
        speaker_buttons.addWidget(self.edit_speaker_button)
        speaker_buttons.addWidget(self.remove_speaker_button)
        speaker_buttons.addWidget(self.load_preset_button)
        speaker_layout.addLayout(speaker_buttons)
        left_layout.addWidget(speaker_group, 1)

        self.measure_speaker_button = QPushButton("2 · Измерить выбранный динамик")
        self.measure_speaker_button.setObjectName("primaryButton")
        self.measure_speaker_button.clicked.connect(self._measure_selected_speaker)
        left_layout.addWidget(self.measure_speaker_button)
        self.calculate_button = QPushButton("Рассчитать настройки для всей системы")
        self.calculate_button.setObjectName("accentButton")
        self.calculate_button.clicked.connect(self._calculate)
        left_layout.addWidget(self.calculate_button)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)
        progress_group = QGroupBox("Ход измерительной серии")
        progress_layout = QVBoxLayout(progress_group)
        self.operation_label = QLabel("Готово к работе. Сначала измерьте правый CDT.")
        self.operation_label.setWordWrap(True)
        progress_layout.addWidget(self.operation_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        progress_layout.addWidget(self.progress)
        self.quality_label = QLabel("Контроль: клиппинг · маркеры · временной дрейф · достоверность фазы")
        self.quality_label.setObjectName("muted")
        self.quality_label.setWordWrap(True)
        progress_layout.addWidget(self.quality_label)
        right_layout.addWidget(progress_group)

        self.phase_plot = XYPlot(
            x_label="Частота, Гц",
            y_label="Фаза, °",
            x_range=(20.0, 20_000.0),
            y_range=(-180.0, 180.0),
            x_scale="log",
        )
        plot_group = QGroupBox("Акустическая фаза · выбранный динамик и его ориентир")
        plot_layout = QVBoxLayout(plot_group)
        plot_layout.addWidget(self.phase_plot)
        right_layout.addWidget(plot_group, 2)

        results_group = QGroupBox("Итоговые настройки Awave A10D")
        results_layout = QVBoxLayout(results_group)
        self.results_table = QTableWidget(0, 7)
        self.results_table.setHorizontalHeaderLabels(
            ("Динамик", "Относ. приход", "Задержка DSP", "Фаза после TA", "Доворот A10D", "Остаточная ошибка", "Валидные точки")
        )
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results_table.setAlternatingRowColors(True)
        self.results_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column, width in ((1, 110), (2, 110), (3, 105), (4, 110), (5, 130), (6, 105)):
            self.results_table.setColumnWidth(column, width)
        results_layout.addWidget(self.results_table, 1)
        export_row = QHBoxLayout()
        self.export_button = QPushButton("Экспортировать CSV…")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._export_csv)
        export_row.addStretch(1)
        export_row.addWidget(self.export_button)
        results_layout.addLayout(export_row)
        right_layout.addWidget(results_group, 2)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes((540, 860))
        root.addWidget(splitter, 1)

        self.status_label = QLabel("USB-микрофон не выбран · AUX не проверен")
        self.status_label.setObjectName("statusBar")
        root.addWidget(self.status_label)

        self.setStyleSheet(
            self.styleSheet()
            + """
            #alignmentRoot { background: #101722; }
            #appTitle { color: #e7edf5; font-size: 19pt; font-weight: 750; letter-spacing: 1.5px; }
            #muted { color: #9aaabd; }
            #routeBanner { background: #1b2b3d; color: #c6d9ed; border: 1px solid #2d4965;
                           border-radius: 8px; padding: 11px 14px; font-weight: 600; }
            #referenceTitle { color: #80c4ff; font-size: 11pt; font-weight: 700; }
            #statusPill { background: #202c3b; color: #a9c8e8; border: 1px solid #344a62;
                          border-radius: 12px; padding: 6px 12px; }
            #primaryButton { background: #245c86; color: white; font-weight: 650; padding: 10px; }
            #accentButton { background: #2f746b; color: white; font-weight: 700; padding: 11px; }
            #statusBar { color: #9aaabd; padding: 5px 2px; }
            QGroupBox { border: 1px solid #2b3a4d; border-radius: 8px; margin-top: 10px;
                        padding: 10px; color: #d7e0eb; font-weight: 650; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QTableWidget { background: #111b28; alternate-background-color: #162232;
                           gridline-color: #28384b; border: 1px solid #2b3a4d; }
            QHeaderView::section { background: #1b2939; color: #c5d0dc; padding: 6px;
                                   border: none; border-right: 1px solid #2b3a4d; }
            QProgressBar { background: #1a2635; border: 1px solid #33475e; border-radius: 4px;
                           text-align: center; min-height: 12px; }
            QProgressBar::chunk { background: #3985bd; border-radius: 3px; }
            QPushButton { padding: 6px 10px; }
            """
        )

    def _launch_worker(self, function, on_success) -> None:
        if self._busy:
            return
        self._set_busy(True)
        worker = _FunctionWorker(function)
        self._pending_success = on_success
        self._active_worker = worker
        worker.signals.status.connect(self.operation_label.setText)
        worker.signals.finished.connect(self._worker_finished)
        worker.signals.failed.connect(self._worker_failed)
        self._pool.start(worker)

    def _worker_finished(self, result) -> None:
        self._set_busy(False)
        self.progress.setValue(100)
        callback = self._pending_success
        self._pending_success = None
        self._active_worker = None
        if callback is not None:
            callback(result)

    def _worker_failed(self, message: str) -> None:
        self._set_busy(False)
        self.progress.setValue(0)
        self._pending_success = None
        self._active_worker = None
        self.operation_label.setText("Операция завершилась ошибкой.")
        self.status_label.setText(message)
        QMessageBox.critical(self, "Ошибка измерения", message)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        for widget in (
            self.refresh_button, self.new_session_button, self.add_speaker_button,
            self.edit_speaker_button, self.remove_speaker_button,
            self.measure_reference_button, self.measure_speaker_button,
            self.calculate_button, self.speaker_table, self.load_preset_button,
        ):
            widget.setEnabled(not busy)
        reference_settings_enabled = not busy and _TIMING_REFERENCE_ID not in self._analyses
        self.microphone_combo.setEnabled(reference_settings_enabled)
        self.output_combo.setEnabled(reference_settings_enabled)
        self.sweep_level_spin.setEnabled(reference_settings_enabled)
        self.refresh_button.setEnabled(reference_settings_enabled)
        self.reference_delay_spin.setEnabled(reference_settings_enabled)
        self.reference_phase_spin.setEnabled(reference_settings_enabled)
        self.progress.setRange(0, 0 if busy else 100)
        if not busy:
            self.progress.setValue(0)

    def _refresh_devices(self) -> None:
        self.operation_label.setText("Поиск USB-микрофонов и стереовыходов…")

        def discover(status):
            status("Проверка устройств ввода и вывода")
            microphones = tuple(self._microphone_port.list_microphones())
            outputs = tuple(
                output for output in self._audio_output_port.list_outputs()
                if output.output_channels >= 2 and _SAMPLE_RATE in output.sample_rates_hz
            )
            return microphones, outputs

        def complete(result):
            self._microphones, self._outputs = result
            self.microphone_combo.blockSignals(True)
            self.output_combo.blockSignals(True)
            self.microphone_combo.clear()
            self.output_combo.clear()
            for mic in self._microphones:
                if _SAMPLE_RATE in mic.sample_rates_hz:
                    self.microphone_combo.addItem(mic.name, mic.device_id)
            for output in self._outputs:
                self.output_combo.addItem(
                    f"{output.name} · {output.host_api}", output.device_id
                )
            saved_microphone = str(self._settings.value("microphone_id", ""))
            saved_output = str(self._settings.value("output_id", ""))
            microphone_index = self.microphone_combo.findData(saved_microphone)
            output_index = self.output_combo.findData(saved_output)
            if microphone_index >= 0:
                self.microphone_combo.setCurrentIndex(microphone_index)
            if output_index >= 0:
                self.output_combo.setCurrentIndex(output_index)
            self.microphone_combo.blockSignals(False)
            self.output_combo.blockSignals(False)
            ready = bool(self.microphone_combo.count() and self.output_combo.count())
            self._save_profile()
            self.status_label.setText(
                "USB-микрофон и стереовыход доступны."
                if ready else "Нужны USB-микрофон 48 кГц и стереовыход 48 кГц."
            )
            self.operation_label.setText(
                "Оборудование готово. Сначала измерьте правый CDT."
                if ready else "Не найден совместимый USB-микрофон или стереовыход."
            )

        self._launch_worker(discover, complete)

    def _new_session(self) -> None:
        if self._busy:
            return
        self._session_id = str(uuid4())
        self._analyses.clear()
        self._result = None
        self.results_table.setRowCount(0)
        self.export_button.setEnabled(False)
        self.reference_status.setText("Ожидает измерения")
        self.reference_delay_spin.setEnabled(True)
        self.reference_phase_spin.setEnabled(True)
        self.microphone_combo.setEnabled(True)
        self.output_combo.setEnabled(True)
        self.sweep_level_spin.setEnabled(True)
        self.refresh_button.setEnabled(True)
        self._refresh_speaker_table()
        self.session_label.setText("Сессия · новая")
        self.operation_label.setText(
            "Новая серия создана. Не перемещайте микрофон до завершения всех измерений."
        )
        self.phase_plot.set_traces(())

    def _phase_reference_options(self, editing_id: str | None = None):
        options = [(_TIMING_REFERENCE_ID, "Правый CDT · временная опора")]
        options.extend(
            (speaker.speaker_id, speaker.name)
            for speaker in self._speakers
            if speaker.speaker_id != editing_id
        )
        return tuple(options)

    def _load_uni_s_preset(self) -> None:
        if (self._speakers or self._analyses) and QMessageBox.question(
            self,
            "Загрузить схему UNI-S",
            "Текущий список динамиков и измерения серии будут сброшены. Продолжить?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) != QMessageBox.StandardButton.Yes:
            return
        left_cdt_id = str(uuid4())
        left_r6_id = str(uuid4())
        right_r6_id = str(uuid4())
        subwoofer_id = str(uuid4())
        self._speakers = [
            AlignmentSpeaker(
                speaker_id=left_cdt_id,
                name="CDT ES-02A · левый",
                low_hz=400.0,
                high_hz=12_000.0,
                phase_reference_id=_TIMING_REFERENCE_ID,
            ),
            AlignmentSpeaker(
                speaker_id=left_r6_id,
                name="Best Balance R6 · левый",
                low_hz=350.0,
                high_hz=450.0,
                phase_reference_id=left_cdt_id,
            ),
            AlignmentSpeaker(
                speaker_id=right_r6_id,
                name="Best Balance R6 · правый",
                low_hz=350.0,
                high_hz=450.0,
                phase_reference_id=_TIMING_REFERENCE_ID,
            ),
            AlignmentSpeaker(
                speaker_id=subwoofer_id,
                name="Recoil PW10D2 · сабвуфер",
                low_hz=60.0,
                high_hz=85.0,
                phase_reference_id=left_r6_id,
            ),
        ]
        self._new_session()
        self._save_profile()
        self._refresh_speaker_table()
        self.status_label.setText(
            "Загружена стартовая схема UNI-S. Проверьте полосы и текущие настройки DSP перед измерением."
        )

    def _add_speaker(self) -> None:
        dialog = _SpeakerDialog(self._phase_reference_options(), parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            speaker = dialog.value()
        except ValueError as exc:
            QMessageBox.warning(self, "Параметры динамика", str(exc))
            return
        self._speakers.append(speaker)
        self._save_profile()
        self._result = None
        self.results_table.setRowCount(0)
        self.export_button.setEnabled(False)
        self._refresh_speaker_table()

    def _edit_speaker(self) -> None:
        index = self._selected_speaker_index()
        if index is None:
            return
        speaker = self._speakers[index]
        dialog = _SpeakerDialog(
            self._phase_reference_options(speaker.speaker_id),
            speaker=speaker,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            updated = dialog.value(speaker.speaker_id)
        except ValueError as exc:
            QMessageBox.warning(self, "Параметры динамика", str(exc))
            return
        self._speakers[index] = updated
        self._save_profile()
        self._new_session()
        self._refresh_speaker_table()

    def _remove_speaker(self) -> None:
        index = self._selected_speaker_index()
        if index is None:
            return
        speaker = self._speakers[index]
        dependants = [item.name for item in self._speakers if item.phase_reference_id == speaker.speaker_id]
        if dependants:
            QMessageBox.warning(
                self, "Нельзя удалить динамик",
                "Сначала переназначьте фазовый ориентир для: " + ", ".join(dependants),
            )
            return
        self._speakers.pop(index)
        self._save_profile()
        self._new_session()
        self._refresh_speaker_table()

    def _selected_speaker_index(self) -> int | None:
        rows = self.speaker_table.selectionModel().selectedRows()
        if not rows:
            return None
        index = rows[0].row()
        return index if 0 <= index < len(self._speakers) else None

    def _refresh_speaker_table(self) -> None:
        self.speaker_table.setRowCount(len(self._speakers))
        for row, speaker in enumerate(self._speakers):
            parent = self._speaker_name(speaker.phase_reference_id)
            analysis = self._analyses.get(speaker.speaker_id)
            measurement_status = (
                "Измерен" if analysis is not None
                else "Готов к замеру" if speaker.phase_reference_id in self._analyses
                else f"Ждёт {parent}"
            )
            values = (
                speaker.name,
                f"{speaker.low_hz:g}–{speaker.high_hz:g}",
                parent,
                measurement_status,
                "—",
                "—",
                "—",
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    item.setData(Qt.ItemDataRole.UserRole, speaker.speaker_id)
                self.speaker_table.setItem(row, column, item)
        self.speaker_table.resizeRowsToContents()

    def _speaker_name(self, speaker_id: str) -> str:
        if speaker_id == _TIMING_REFERENCE_ID:
            return "Правый CDT"
        return next((speaker.name for speaker in self._speakers if speaker.speaker_id == speaker_id), "Не выбран")

    def _set_speaker_status(self, speaker_id: str, status: str) -> None:
        for row, speaker in enumerate(self._speakers):
            if speaker.speaker_id == speaker_id:
                item = self.speaker_table.item(row, 3)
                if item is not None:
                    item.setText(status)
                return

    def _measure_reference(self) -> None:
        if self.microphone_combo.currentData() is None or self.output_combo.currentData() is None:
            QMessageBox.warning(self, "Оборудование", "Сначала выберите USB-микрофон и стереовыход.")
            return
        if self._analyses:
            answer = QMessageBox.question(
                self, "Повторное измерение опоры",
                "Повторное измерение правого CDT аннулирует все измерения этой серии. "
                "Создать новую серию и продолжить?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            self._new_session()
        if not self._confirm_route(
            "Измерение правого CDT",
            "Убедитесь, что AUX R / DSP R направлен только на правый CDT. "
            "AUX L должен быть отключён от остальных динамиков. "
            "Во время измерения правый CDT воспроизведёт Sweep и временные маркеры.",
        ):
            return
        self._capture(_TIMING_REFERENCE_ID, output_channel=1, speaker_name="Правый CDT")

    def _measure_selected_speaker(self) -> None:
        index = self._selected_speaker_index()
        if index is None:
            QMessageBox.information(self, "Измерение", "Выберите динамик в списке.")
            return
        if _TIMING_REFERENCE_ID not in self._analyses:
            QMessageBox.warning(self, "Временная опора", "Сначала измерьте правый CDT.")
            return
        speaker = self._speakers[index]
        if speaker.phase_reference_id not in self._analyses:
            QMessageBox.warning(
                self, "Фазовый ориентир",
                f"Сначала измерьте выбранный фазовый ориентир: {self._speaker_name(speaker.phase_reference_id)}.",
            )
            return
        if self.microphone_combo.currentData() is None or self.output_combo.currentData() is None:
            QMessageBox.warning(self, "Оборудование", "Сначала выберите USB-микрофон и стереовыход.")
            return
        message = (
            f"Измеряемый динамик: {speaker.name}.\n\n"
            "Проверьте маршрутизацию DSP:\n"
            "• AUX R / DSP R → правый CDT (временная опора остаётся активной);\n"
            f"• AUX L / DSP L → только {speaker.name};\n"
            "• остальные динамики не должны воспроизводить тестовый Sweep.\n\n"
            "Микрофон должен оставаться неподвижным в одной точке."
        )
        if self._confirm_route("Подтверждение маршрутизации DSP", message):
            self._capture(speaker.speaker_id, output_channel=0, speaker_name=speaker.name)

    def _confirm_route(self, title: str, message: str) -> bool:
        return QMessageBox.question(
            self, title, message,
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Ok,
        ) == QMessageBox.StandardButton.Ok

    def _capture(self, speaker_id: str, *, output_channel: int, speaker_name: str) -> None:
        self._result = None
        self.results_table.setRowCount(0)
        self.export_button.setEnabled(False)
        microphone_id = str(self.microphone_combo.currentData())
        output_id = str(self.output_combo.currentData())
        session_id = self._session_id
        level_dbfs = self.sweep_level_spin.value()

        def capture(status):
            status(f"Открытие аудиопотоков · {speaker_name}")
            settings = SweepSettings(
                sample_rate_hz=_SAMPLE_RATE,
                duration_seconds=5.0,
                start_frequency_hz=20.0,
                end_frequency_hz=20_000.0,
                sweep_level_dbfs=level_dbfs,
                sweep_channel=output_channel,
                reference_channel=1,
            )
            stimulus = CreateSweepStimulus().execute(settings)
            audio_session = OpenMeasurementAudioSession(
                self._microphone_port, self._audio_output_port
            ).execute(
                microphone_id=microphone_id,
                output_id=output_id,
                sample_rate_hz=_SAMPLE_RATE,
                microphone_channel=0,
                output_channels=2,
                block_size_frames=_BLOCK_SIZE,
            )
            try:
                status(f"Запись Sweep · {speaker_name}")
                acquisition = RunSweepAcquisition().execute(
                    audio_session,
                    stimulus,
                    block_size_frames=_BLOCK_SIZE,
                    post_roll_seconds=0.5,
                )
            finally:
                audio_session.close()
            status(f"Анализ импульса и фазы · {speaker_name}")
            analysis = AnalyzeAcquiredSweep().execute(
                acquisition,
                stimulus,
                timing_reference_id=_TIMING_REFERENCE_ID,
                timing_session_id=session_id,
            )
            if analysis.arrival_onset_confidence_db < 8.0:
                raise ValueError(
                    f"Недостаточная достоверность прямого прихода: "
                    f"{analysis.arrival_onset_confidence_db:.1f} dB. "
                    "Измерение не принято; проверьте уровень и шум."
                )
            return speaker_id, analysis, acquisition

        def complete(result):
            measured_id, analysis, acquisition = result
            self._analyses[measured_id] = analysis
            metrics = acquisition.capture_level_metrics
            details = (
                f"Прямой приход {analysis.arrival_delay_ms:.3f} мс · "
                f"достоверность {analysis.arrival_onset_confidence_db:.1f} dB · "
                f"дрейф {analysis.clock_drift_ppm:+.1f} ppm · "
                f"пик {metrics.peak_dbfs:.1f} dBFS"
            )
            if measured_id == _TIMING_REFERENCE_ID:
                self.reference_status.setText("Измерен · " + details)
                self.session_label.setText("Сессия · временная опора готова")
                self.reference_delay_spin.setEnabled(False)
                self.reference_phase_spin.setEnabled(False)
                self.microphone_combo.setEnabled(False)
                self.output_combo.setEnabled(False)
                self.sweep_level_spin.setEnabled(False)
                self.refresh_button.setEnabled(False)
            else:
                self._set_speaker_status(measured_id, "Измерен")
            self.operation_label.setText(f"Измерение принято: {self._speaker_name(measured_id)}")
            self.quality_label.setText(details)
            self.status_label.setText("Измерение прошло контроль целостности и достоверности.")
            self._result = None
            self.results_table.setRowCount(0)
            self.export_button.setEnabled(False)
            self._refresh_speaker_table()
            self._update_phase_plot()

        self.progress.setValue(5)
        self._launch_worker(capture, complete)

    def _calculate(self) -> None:
        if _TIMING_REFERENCE_ID not in self._analyses:
            QMessageBox.warning(self, "Расчёт", "Сначала измерьте правый CDT.")
            return
        missing = [speaker.name for speaker in self._speakers if speaker.speaker_id not in self._analyses]
        if missing:
            QMessageBox.warning(
                self, "Не все динамики измерены",
                "Сначала завершите измерения: " + ", ".join(missing),
            )
            return
        current_delays = {_TIMING_REFERENCE_ID: self.reference_delay_spin.value()}
        current_phases = {_TIMING_REFERENCE_ID: float(self.reference_phase_spin.value())}
        bands = {}
        parents = {}
        for speaker in self._speakers:
            current_delays[speaker.speaker_id] = speaker.current_delay_ms
            current_phases[speaker.speaker_id] = speaker.current_phase_deg
            bands[speaker.speaker_id] = (speaker.low_hz, speaker.high_hz)
            parents[speaker.speaker_id] = speaker.phase_reference_id

        analyses = dict(self._analyses)

        def calculate(status):
            status("Расчёт общей временной шкалы и фазовых корректировок")
            return AnalyzeReferenceAlignment().execute(
                analyses,
                reference_speaker_id=_TIMING_REFERENCE_ID,
                alignment_bands_hz=bands,
                phase_reference_by_speaker=parents,
                current_delays_ms=current_delays,
                current_phase_rotation_deg=current_phases,
            )

        def complete(result):
            self._result = result
            self._render_results(result)
            self.export_button.setEnabled(True)
            self.operation_label.setText("Расчёт завершён. Перенесите настройки в Awave A10D и выполните контрольные измерения.")
            self.status_label.setText("Рекомендации рассчитаны по всем принятым измерениям.")

        self._launch_worker(calculate, complete)

    def _render_results(self, result: ReferenceAlignmentResult) -> None:
        self.results_table.setRowCount(len(result.recommendations))
        names = {_TIMING_REFERENCE_ID: "Правый CDT"}
        names.update({speaker.speaker_id: speaker.name for speaker in self._speakers})
        for row, recommendation in enumerate(result.recommendations):
            values = (
                names.get(recommendation.speaker_id, recommendation.speaker_id),
                f"{recommendation.relative_arrival_ms:+.3f} мс",
                f"{recommendation.delay_ms:.3f} мс",
                f"{recommendation.phase_difference_deg:+.1f}°",
                f"{recommendation.phase_rotation_deg:.0f}°",
                f"{recommendation.residual_phase_rms_deg:.1f}°",
                "—" if recommendation.valid_bin_count == 0 else str(recommendation.valid_bin_count),
            )
            for column, value in enumerate(values):
                self.results_table.setItem(row, column, QTableWidgetItem(value))
        for row, speaker in enumerate(self._speakers):
            recommendation = next(
                item for item in result.recommendations if item.speaker_id == speaker.speaker_id
            )
            self.speaker_table.setItem(row, 4, QTableWidgetItem(f"{recommendation.delay_ms:.3f}"))
            self.speaker_table.setItem(row, 5, QTableWidgetItem(f"{recommendation.phase_rotation_deg:.0f}°"))
            self.speaker_table.setItem(row, 6, QTableWidgetItem(f"{recommendation.residual_phase_rms_deg:.1f}°"))

    def _update_phase_plot(self) -> None:
        index = self._selected_speaker_index()
        if index is None:
            self.phase_plot.set_traces(())
            return
        speaker = self._speakers[index]
        target = self._analyses.get(speaker.speaker_id)
        reference = self._analyses.get(speaker.phase_reference_id)
        if target is None or reference is None:
            self.phase_plot.set_traces(())
            return
        traces = []
        for label, analysis, color in (
            (self._speaker_name(speaker.phase_reference_id), reference, "#55a8e8"),
            (speaker.name, target, "#e5ad5b"),
        ):
            frequencies = np.asarray(analysis.frequencies_hz, dtype=float)
            phase = np.degrees(np.asarray(analysis.phase_rad, dtype=float))
            wrapped = (phase + 180.0) % 360.0 - 180.0
            valid = (
                np.array(analysis.phase_valid_mask, dtype=bool, copy=True)
                if analysis.phase_valid_mask is not None
                else np.isfinite(phase)
            )
            valid &= np.isfinite(frequencies) & (frequencies >= 20.0) & (frequencies <= 20_000.0)
            selected = (frequencies >= 20.0) & (frequencies <= 20_000.0)
            frequencies = frequencies[selected]
            wrapped = wrapped[selected]
            valid = valid[selected]
            traces.append(
                XYTrace(
                    label=label,
                    x_values=tuple(float(value) for value in frequencies),
                    y_values=tuple(float(value) for value in wrapped),
                    valid_mask=tuple(bool(value) for value in valid),
                    color=color,
                )
            )
        self.phase_plot.set_traces(traces)

    def _export_csv(self) -> None:
        if self._result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт настроек", "awave-alignment.csv", "CSV (*.csv)"
        )
        if not path:
            return
        names = {_TIMING_REFERENCE_ID: "Правый CDT"}
        names.update({speaker.speaker_id: speaker.name for speaker in self._speakers})
        with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream, delimiter=";")
            writer.writerow(
                ("Динамик", "Относительный приход, мс", "Задержка DSP, мс",
                 "Фаза после TA, град", "Доворот A10D, град",
                 "Остаточная ошибка, град", "Валидных точек")
            )
            for item in self._result.recommendations:
                writer.writerow(
                    (names.get(item.speaker_id, item.speaker_id),
                     f"{item.relative_arrival_ms:.6f}", f"{item.delay_ms:.6f}",
                     f"{item.phase_difference_deg:.3f}", f"{item.phase_rotation_deg:.0f}",
                     f"{item.residual_phase_rms_deg:.3f}", item.valid_bin_count)
                )
        self.status_label.setText(f"Результат сохранён: {path}")
