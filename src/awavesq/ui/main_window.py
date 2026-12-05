"""Main PySide6 application shell for project-level AwaveSQ workflows.

The shell exposes only operations backed by existing application services. Audio
capture, measurement analysis and device writes are deliberately not simulated.
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import replace
from datetime import UTC, datetime
import json
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLineEdit, QSpinBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QInputDialog,
    QDockWidget,
)

from awavesq.application.project_session import ActiveProjectSession
from awavesq.application.use_cases.mmm import (
    MmmAnalysisResult,
    RunMmmMeasurement,
)
from awavesq.application.use_cases.sweep import CreateSweepStimulus
from awavesq.application.use_cases.sweep_acquisition import RunSweepAcquisition, AnalyzeAcquiredSweep
from awavesq.core.sweep import SweepAnalysis, derive_group_delay_valid_mask
from awavesq.application.use_cases.acoustic_preflight import RunAcousticPreflight
from awavesq.application.use_cases.noise_preflight import NoisePreflightResult
from awavesq.application.use_cases.auto_level_setup import AutoLevelSetup, AutoLevelSetupResult
from awavesq.application.use_cases.audio_devices import OpenMeasurementAudioSession
from awavesq.application.ports.assistant_conversation import AssistantConversationPort
from awavesq.application.ports.cloud_provider_settings import CloudProviderSettingsPort
from awavesq.application.ports.project_storage import ProjectStoragePort
from awavesq.application.ports.audio import AudioOutputPort, UsbMicrophonePort
from awavesq.application.microphone_profiles import detect_usb_microphone_profile
from awavesq.application.measurement_compatibility import (
    validate_mmm_compatibility,
    validate_sweep_compatibility,
)
from awavesq.domain.measurement import MeasurementSettings, MmmSettings, SweepSettings
from awavesq.infrastructure.microphone_calibration_store import MicrophoneCalibrationStore
from awavesq.domain.project import Project, ProjectMeasurement, ProjectTargetCurve
from awavesq.application.target_curve_file import parse_target_curve_txt
from awavesq.domain.system_configuration import (
    AcousticCrossover, CrossoverAlignment, CrossoverKind, SpeakerPosition,
    SpeakerSide, SpeakerType, SystemConfiguration, VehicleSpeaker,
)
from awavesq.ui.agent_status import AgentStatusWidget
from awavesq.ui.measurement_preparation_panel import MeasurementPreparationPanel
from awavesq.ui.measurement_task import MeasurementTask
from awavesq.ui.components.frequency_response_plot import FrequencyResponsePlot, FrequencyTrace
from awavesq.ui.components.xy_plot import XYPlot, XYTrace
from awavesq.ui.theme import apply_dark_theme


def _phase_plot_valid_mask(phase_degrees: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Preserve unwrapped phase samples while excluding non-finite values."""
    phase = np.asarray(phase_degrees, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)
    if phase.ndim != 1 or valid.shape != phase.shape:
        raise ValueError("Phase values and validity mask must be matching 1D arrays.")
    return valid.copy() & np.isfinite(phase)


class AwaveSQMainWindow(QMainWindow):
    """Project shell with explicit create/open/save and honest feature status."""

    def __init__(
        self,
        storage: ProjectStoragePort,
        project_session: ActiveProjectSession | None = None,
        provider_settings_factory: Callable[[], CloudProviderSettingsPort] | None = None,
        assistant_service_factory: Callable[[], AssistantConversationPort] | None = None,
        usb_microphone_port: UsbMicrophonePort | None = None,
        audio_output_port: AudioOutputPort | None = None,
        calibration_store: MicrophoneCalibrationStore | None = None,
    ) -> None:
        super().__init__()
        self._storage = storage
        self._provider_settings_factory = provider_settings_factory
        self._assistant_service_factory = assistant_service_factory
        self._usb_microphone_port = usb_microphone_port
        self._audio_output_port = audio_output_port
        self._calibration_store = calibration_store
        self._selected_calibration = None
        self._selected_microphone = None
        self._known_microphones = ()
        self._known_input_candidates = ()
        self._known_outputs = ()
        self._project_session = project_session or ActiveProjectSession()
        self._project: Project | None = None
        self._measurement_arrays: dict[str, np.ndarray] = {}
        self._project_path: Path | None = None
        self._dirty = False
        self._provider_window: QWidget | None = None
        self._acoustic_preflight_task: MeasurementTask | None = None
        self._measurement_task: MeasurementTask | None = None
        self._audio_discovery_task: MeasurementTask | None = None
        self._measurement_speaker_options: dict[
            str, tuple[str | None, str, str, float | None, float | None, str | None]
        ] = {}
        self._sweep_reference_speaker_options: dict[
            str, tuple[str | None, str, str]
        ] = {}
        self._sweep_session_id: str | None = None
        self._sweep_session_context: tuple[object, ...] | None = None

        self.setWindowTitle("AwaveSQ")
        self.setMinimumSize(900, 600)
        self.resize(1280, 800)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(6)

        header = QHBoxLayout()
        brand = QVBoxLayout()
        title = QLabel("AwaveSQ")
        title.setObjectName("appTitle")
        self.app_subtitle_label = QLabel("Измерения и настройка автомобильной аудиосистемы")
        self.app_subtitle_label.setObjectName("muted")
        brand.addWidget(title)
        brand.addWidget(self.app_subtitle_label)
        header.addLayout(brand)
        header.addStretch(1)
        self.audio_status_label = QLabel("Audio I/O: не подключено")
        self.audio_status_label.setObjectName("muted")
        self.audio_status_label.setToolTip(
            "MMM и Sweep запускают реальный USB-захват. Статус показывает только обнаружение устройств, "
            "а не подтверждение точности измерительного тракта."
        )
        self.calibration_status_label = QLabel("Калибровка: не выбрана")
        self.calibration_status_label.setObjectName("muted")
        self.dsp_status_label = QLabel("DSP: не подключён")
        self.dsp_status_label.setObjectName("muted")
        header.addWidget(self.audio_status_label)
        header.addWidget(self.calibration_status_label)
        header.addWidget(self.dsp_status_label)
        self.agent_status_widget: AgentStatusWidget | None = None
        if sys.platform == "win32":
            # Do not launch PowerShell/network/model setup during ordinary app startup.
            # The user can start it explicitly with the widget's Retry action.
            self.agent_status_widget = AgentStatusWidget(self, auto_start=False)
            header.addWidget(self.agent_status_widget)

        self.new_button = QPushButton("Новый проект")
        self.open_button = QPushButton("Открыть")
        self.save_button = QPushButton("Сохранить")
        self.providers_button = QPushButton("AI-провайдеры")
        header.addWidget(self.new_button)
        header.addWidget(self.open_button)
        header.addWidget(self.save_button)
        header.addWidget(self.providers_button)
        root.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(7)
        self.navigation = QListWidget()
        self.navigation.setObjectName("navigation")
        self.navigation.setFixedWidth(142)
        self.navigation.addItems(
            [
                "Обзор",
                "Измерения",
                "Анализ",
                "Эквализация",
                "Сведение полос",
                "DSP",
                "Данные проекта",
                "AI-ассистент",
            ]
        )
        self.navigation.setCurrentRow(0)
        body.addWidget(self.navigation)

        self.dsp_eq_export_panel = None
        self.profiles_table = None
        self.targets_table = None
        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_overview_page())
        self.pages.addWidget(self._build_measurements_page())
        self.pages.addWidget(self._build_analysis_page())
        self._lazy_page_builders = {
            3: self._build_eq_export_page,
            4: self._build_crossover_alignment_page,
            5: self._build_dsp_configuration_page,
            6: lambda: self._build_table_page(
                "Целевые кривые",
                ("Название", "Точек", "Диапазон частот", "Диапазон уровня"),
            ),
            7: self._build_assistant_page,
        }
        for _page_index in range(3, 8):
            placeholder = QWidget()
            placeholder.setObjectName("lazyWorkspacePlaceholder")
            self.pages.addWidget(placeholder)
        body.addWidget(self.pages, 1)
        root.addLayout(body, 1)

        self.inspector_dock = QDockWidget("Инспектор", self)
        self.inspector_dock.setObjectName("inspectorDock")
        self.inspector_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.inspector_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        inspector_content = QWidget()
        inspector_layout = QVBoxLayout(inspector_content)
        inspector_layout.setContentsMargins(14, 14, 14, 14)
        self.inspector_heading = QLabel("Обзор проекта")
        self.inspector_heading.setStyleSheet("font-size: 11pt; font-weight: 650;")
        self.inspector_description = QLabel(
            "Здесь отображаются свойства выбранного измерения, фильтра, канала или проекта."
        )
        self.inspector_description.setObjectName("muted")
        self.inspector_description.setWordWrap(True)
        inspector_layout.addWidget(self.inspector_heading)
        inspector_layout.addWidget(self.inspector_description)
        inspector_layout.addStretch(1)
        self.inspector_dock.setWidget(inspector_content)
        self.inspector_dock.setMinimumWidth(220)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.inspector_dock)
        menu_bar = self.menuBar()
        project_menu = menu_bar.addMenu("Проект")
        project_menu.addAction("Новый проект", self._new_project_dialog, "Ctrl+N")
        project_menu.addAction("Открыть проект…", self._open_dialog, "Ctrl+O")
        project_menu.addAction("Сохранить проект", self._save_dialog, "Ctrl+S")
        project_menu.addSeparator()
        project_menu.addAction("Настройки AI-провайдеров…", self._open_provider_settings)

        tools_menu = menu_bar.addMenu("Инструменты")
        tools_menu.addAction("Обновить аудиоустройства", self._refresh_audio_devices_async)
        tools_menu.addAction("Проверить совместимость измерительного тракта", self._check_measurement_compatibility)
        tools_menu.addSeparator()
        tools_menu.addAction("Запустить MMM", lambda: self._start_measurement_run("mmm"))
        tools_menu.addAction("Запустить Sweep", lambda: self._start_measurement_run("sweep"))

        view_menu = menu_bar.addMenu("Вид")
        view_menu.addAction(self.inspector_dock.toggleViewAction())
        view_menu.addSeparator()
        for page_index, page_name in enumerate(
            ("Обзор", "Измерения", "Анализ", "Эквализация", "Сведение полос",
             "DSP", "Данные проекта", "AI-ассистент")
        ):
            action = view_menu.addAction(page_name)
            action.triggered.connect(
                lambda checked=False, index=page_index: self.navigation.setCurrentRow(index)
            )

        self.status = QLabel("Проект не открыт")
        self.status.setObjectName("statusBarText")
        root.addWidget(self.status)

        self.new_button.clicked.connect(self._new_project_dialog)
        self.open_button.clicked.connect(self._open_dialog)
        self.save_button.clicked.connect(self._save_dialog)
        self.navigation.currentRowChanged.connect(self._on_navigation_changed)
        self.providers_button.clicked.connect(self._open_provider_settings)
        self.refresh_audio_devices_button.clicked.connect(self._refresh_audio_devices_async)
        self.usb_microphone_combo.currentIndexChanged.connect(self._update_calibration_status)
        self.audio_output_combo.currentIndexChanged.connect(self._on_output_device_changed)
        self.calibration_orientation_combo.currentIndexChanged.connect(self._update_calibration_status)
        self.select_calibration_button.clicked.connect(self._select_microphone_calibration)
        self.measurement_mode_combo.currentIndexChanged.connect(self._on_measurement_mode_changed)
        self.measurement_preflight_button.clicked.connect(self._check_measurement_compatibility)
        self.run_acoustic_preflight_button.clicked.connect(self._run_acoustic_preflight)
        self.run_mmm_button.clicked.connect(lambda: self._start_measurement_run("mmm"))
        self.run_sweep_button.clicked.connect(lambda: self._start_measurement_run("sweep"))
        self.cancel_measurement_button.clicked.connect(self._cancel_measurement_run)

        apply_dark_theme(self)
        self._refresh()
        if self._usb_microphone_port is not None and self._audio_output_port is not None:
            # PortAudio capability probes and Windows PnP/PowerShell enumeration
            # can take several seconds. Never run them inside the constructor:
            # let Qt display the main window before starting device discovery.
            QTimer.singleShot(0, self._refresh_audio_devices_async)

    def set_audio_ports(
        self,
        microphone_port,
        output_port,
        *,
        on_discovery_finished: Callable[[], None] | None = None,
    ) -> None:
        """Attach audio ports and optionally report completion of background discovery."""
        self._usb_microphone_port = microphone_port
        self._audio_output_port = output_port
        self._refresh_audio_devices_async(on_finished=on_discovery_finished)

    def set_audio_backend_error(self, message: str) -> None:
        """Expose backend initialization failures instead of silently hiding their cause."""
        self._usb_microphone_port = None
        self._audio_output_port = None
        self.usb_microphone_combo.clear()
        self.audio_output_combo.clear()
        detail = str(message).strip() or "Причина не указана."
        self.audio_devices_detail_label.setText(
            f"Не удалось инициализировать Windows audio backend: {detail}"
        )
        self.audio_status_label.setText("Audio I/O: ошибка backend")

    def closeEvent(self, event) -> None:
        """Do not destroy a live audio worker or its device streams."""
        if (
            (self._acoustic_preflight_task is not None and self._acoustic_preflight_task.is_running)
            or (self._measurement_task is not None and self._measurement_task.is_running)
            or (self._audio_discovery_task is not None and self._audio_discovery_task.is_running)
        ):
            QMessageBox.information(
                self,
                "Операция выполняется",
                "Дождитесь завершения фоновой операции. После этого окно можно будет закрыть.",
            )
            event.ignore()
            return
        event.accept()

    def _update_inspector(self, page_index: int) -> None:
        """Update contextual help without owning workspace or measurement state."""
        graph_first = page_index == 2
        self.inspector_dock.setVisible(not graph_first)
        self.app_subtitle_label.setVisible(not graph_first)
        self.audio_status_label.setVisible(not graph_first)
        self.calibration_status_label.setVisible(not graph_first)
        self.dsp_status_label.setVisible(not graph_first)
        if self.agent_status_widget is not None:
            self.agent_status_widget.setVisible(not graph_first)
        summaries = {
            0: ("Обзор проекта", "Состояние проекта, количество данных и общие предупреждения."),
            1: ("Измерительное оборудование", "Выбранные устройства, маршрутизация, уровни и калибровка появятся здесь после подключения audio I/O."),
            2: ("Анализ измерения", "Выберите трассу, чтобы просмотреть её происхождение, качество и параметры отображения."),
            3: ("Параметры эквализации", "Выбранные фильтры, ограничения AutoEQ и расчёт запаса по уровню будут показаны здесь."),
            4: ("Сведение полос", "Параметры пары полос, общая временная опора и оценка комплексной суммы."),
            5: ("DSP-профиль", "Свойства каналов и фильтров профиля. Нативная связь с A10D пока не подключена."),
            6: ("Данные проекта", "Выберите целевую кривую или другой объект проекта для просмотра подробностей."),
            7: ("AI-ассистент", "Контекст запроса и предлагаемые изменения должны быть видны до отправки или применения."),
        }
        heading, description = summaries.get(
            page_index, ("Инспектор", "Нет доступного контекстного объекта.")
        )
        self.inspector_heading.setText(heading)
        self.inspector_description.setText(description)

    def _build_overview_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 18, 20, 18)
        self.project_heading = QLabel("Проект не открыт")
        self.project_heading.setObjectName("appTitle")
        layout.addWidget(self.project_heading)
        self.project_description = QLabel(
            "Создайте новый проект или откройте существующий файл .awavesq."
        )
        self.project_description.setWordWrap(True)
        self.project_description.setObjectName("muted")
        layout.addWidget(self.project_description)

        self.summary_labels: dict[str, QLabel] = {}
        cards = QHBoxLayout()
        for key, caption in (
            ("measurements", "Измерения"),
            ("profiles", "DSP-профили"),
            ("targets", "Целевые кривые"),
            ("autoeq", "Результаты AutoEQ"),
        ):
            card = QWidget()
            card.setStyleSheet(
                "background:#142238;border:1px solid #253b58;border-radius:10px;"
            )
            card_layout = QVBoxLayout(card)
            value = QLabel("—")
            value.setStyleSheet("font-size:26px;font-weight:700;color:#f8fafc;border:0;")
            label = QLabel(caption)
            label.setObjectName("muted")
            label.setStyleSheet("border:0;")
            card_layout.addWidget(value)
            card_layout.addWidget(label)
            cards.addWidget(card)
            self.summary_labels[key] = value
        layout.addLayout(cards)

        self.project_details = QLabel(
            "Проектные данные будут показаны здесь. Измерения и настройки хранятся "
            "внутри файла проекта; ключи AI-провайдеров — отдельно в системном хранилище."
        )
        self.project_details.setWordWrap(True)
        self.project_details.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.project_details.setStyleSheet(
            "background:#111c2e;border:1px solid #253247;border-radius:9px;padding:16px;"
        )
        layout.addWidget(self.project_details, 1)
        return page

    def _build_analysis_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(7, 5, 7, 6)
        layout.setSpacing(5)

        heading = QLabel("Анализ")
        heading.setObjectName("pageTitle")
        description = QLabel("АЧХ · фаза · групповая задержка · импульсная характеристика")
        description.setObjectName("muted")
        layout.addWidget(heading)
        layout.addWidget(description)

        self.analysis_quality_label = QLabel(
            "Нет результата MMM. График отображает только переданные результаты анализа."
        )
        self.analysis_quality_label.setObjectName("muted")
        self.analysis_quality_label.setWordWrap(True)
        self.analysis_quality_label.setMaximumHeight(38)
        layout.addWidget(self.analysis_quality_label)

        graph_toolbar = QHBoxLayout()
        graph_toolbar.setContentsMargins(0, 0, 0, 0)
        graph_toolbar.setSpacing(5)
        self.analysis_autoscale_button = QPushButton("Автомасштаб dB")
        self.analysis_autoscale_button.setObjectName("analysisAutoscaleButton")
        self.analysis_autoscale_button.setToolTip("Подогнать вертикальную шкалу dB по валидным точкам видимого диапазона частот.")
        self.analysis_reset_button = QPushButton("Сброс масштаба")
        self.analysis_reset_button.setObjectName("analysisResetButton")
        self.analysis_reset_button.setToolTip("Вернуть полный диапазон частот и последний автоматически подобранный масштаб остальных графиков.")
        graph_hint = QLabel("Колесо: масштаб X · Shift+колесо: Y · средняя кнопка: панорама · двойной щелчок: сброс")
        graph_hint.setObjectName("muted")
        graph_toolbar.addWidget(self.analysis_autoscale_button)
        graph_toolbar.addWidget(self.analysis_reset_button)
        graph_toolbar.addStretch(1)
        graph_toolbar.addWidget(graph_hint)
        layout.addLayout(graph_toolbar)

        self.analysis_tabs = QTabWidget()
        self.analysis_tabs.setDocumentMode(True)
        self.analysis_tabs.setMovable(False)
        self.analysis_plot = FrequencyResponsePlot()
        self.phase_plot = XYPlot(
            x_label="Частота, Гц",
            y_label="Фаза, °",
            x_range=(20.0, 20_000.0),
            y_range=(-180.0, 180.0),
            x_scale="log",
            x_ticks=((20.0, "20"), (100.0, "100"), (1_000.0, "1k"),
                     (10_000.0, "10k"), (20_000.0, "20k")),
            y_ticks=tuple((float(value), str(value)) for value in (-180, -120, -60, 0, 60, 120, 180)),
        )
        self.impulse_plot = XYPlot(
            x_label="Время, мс",
            y_label="Амплитуда",
            x_range=(0.0, 50.0),
            y_range=(-1.0, 1.0),
            x_ticks=((0.0, "0"), (5.0, "5"), (10.0, "10"), (20.0, "20"), (30.0, "30"), (40.0, "40"), (50.0, "50")),
            y_ticks=((-1.0, "-1"), (-0.5, "-0.5"), (0.0, "0"), (0.5, "0.5"), (1.0, "1")),
        )
        self.group_delay_plot = XYPlot(
            x_label="Частота, Гц",
            y_label="Групповая задержка, мс",
            x_range=(20.0, 20_000.0),
            y_range=(-10.0, 10.0),
            x_scale="log",
        )
        self.analysis_tabs.addTab(self.analysis_plot, "АЧХ")
        self.analysis_tabs.addTab(self.phase_plot, "Фаза")
        self.analysis_tabs.addTab(self.group_delay_plot, "Групповая задержка")
        self.analysis_tabs.addTab(self.impulse_plot, "Импульсная")
        layout.addWidget(self.analysis_tabs, 1)
        self.analysis_autoscale_button.clicked.connect(lambda _checked=False: self.analysis_plot.autoscale_level())
        self.analysis_reset_button.clicked.connect(self._reset_analysis_view)
        return page

    def _reset_analysis_view(self) -> None:
        self.analysis_plot.reset_view()
        self.phase_plot.reset_view()
        self.group_delay_plot.reset_view()
        self.impulse_plot.reset_view()

    def _unique_analysis_trace_label(self, requested: str) -> str:
        existing = {trace.label for trace in self.analysis_plot.traces}
        if requested not in existing:
            return requested
        suffix = 2
        while f"{requested} ({suffix})" in existing:
            suffix += 1
        return f"{requested} ({suffix})"

    def display_mmm_result(
        self,
        result: MmmAnalysisResult,
        *,
        label: str = "MMM",
        color: str = "#55b6f6",
    ) -> None:
        """Render an application MMM result without recalculating acoustic data."""
        if not isinstance(result, MmmAnalysisResult):
            raise TypeError("result must be an MmmAnalysisResult.")
        label = self._unique_analysis_trace_label(label)
        trace = FrequencyTrace(
            label=label,
            frequency_hz=tuple(result.frequencies_hz),
            level_db=tuple(result.normalized_response_db),
            valid_mask=tuple(result.valid_mask),
            color=color,
        )
        self.analysis_plot.set_traces((*self.analysis_plot.traces, trace))
        valid_count = int(np.count_nonzero(result.valid_mask))
        total_count = int(result.valid_mask.size)
        coherence_count = int(np.count_nonzero(result.coherence_valid_mask))
        clipping = max(result.input_clipped_fraction, result.reference_clipped_fraction)
        if clipping > 0.0:
            summary = (
                f"ВНИМАНИЕ: обнаружен клиппинг. Сегментов: {result.segments_averaged}; "
                f"эквивалентных усреднений по модели Welch ≈ {result.effective_averages:.1f}; "
                f"достоверные точки АЧХ: {valid_count}/{total_count}; "
                f"вход/опора: {result.input_clipped_fraction * 100:.4f}% / "
                f"{result.reference_clipped_fraction * 100:.4f}%."
            )
        else:
            summary = (
                f"{result.segments_averaged} сегм. (эквивалентных усреднений по модели Welch ≈ {result.effective_averages:.1f}); "
                f"достоверные точки АЧХ: "
                f"{valid_count}/{total_count}; когерентность доступна: "
                f"{coherence_count}/{total_count}; клиппинг входа/опоры: 0%; "
                f"частотный шаг FFT: {result.response_fft_bin_spacing_hz:.2f} Hz."
            )
        self.analysis_quality_label.setText(summary)

    def display_sweep_result(
        self,
        result: SweepAnalysis,
        *,
        label: str = "Sweep",
        color: str = "#e3a34b",
    ) -> None:
        """Render the measured Sweep magnitude without recalculating the transfer function."""
        if not isinstance(result, SweepAnalysis):
            raise TypeError("result must be a SweepAnalysis.")
        label = self._unique_analysis_trace_label(label)
        valid_mask = result.magnitude_valid_mask
        if valid_mask is None:
            valid_mask = np.isfinite(result.magnitude_db)
        trace = FrequencyTrace(
            label=label,
            frequency_hz=tuple(result.frequencies_hz),
            level_db=tuple(result.magnitude_db),
            valid_mask=tuple(valid_mask),
            color=color,
        )
        self.analysis_plot.set_traces((*self.analysis_plot.traces, trace))
        phase_valid = (
            np.asarray(result.phase_valid_mask, dtype=bool)
            if result.phase_valid_mask is not None
            else np.isfinite(result.phase_rad)
        )
        phase_degrees = np.degrees(np.asarray(result.phase_rad, dtype=np.float64))
        phase_plot_valid = _phase_plot_valid_mask(phase_degrees, phase_valid)
        phase_trace = XYTrace(
            label=f"{label} — фаза",
            x_values=tuple(result.frequencies_hz),
            y_values=tuple(phase_degrees),
            valid_mask=tuple(phase_plot_valid),
            color="#a78bfa",
        )
        all_phase_traces = (*self.phase_plot.traces, phase_trace)
        self.phase_plot.set_traces(all_phase_traces)
        phase_samples = [
            value for item in self.phase_plot.visible_traces
            for value, valid in zip(item.y_values, item.valid_mask, strict=True) if valid
        ]
        if phase_samples:
            phase_min, phase_max = min(phase_samples), max(phase_samples)
            phase_padding = max((phase_max - phase_min) * 0.08, 5.0)
            self.phase_plot.set_ranges(
                (20.0, 20_000.0),
                (phase_min - phase_padding, phase_max + phase_padding),
                remember=True,
            )
        group_delay_values = np.asarray(result.group_delay_ms, dtype=np.float64)
        group_delay_valid = np.asarray(result.group_delay_valid_mask, dtype=bool)
        group_delay_trace = XYTrace(
            label=f"{label} — групповая задержка",
            x_values=tuple(result.frequencies_hz),
            y_values=tuple(group_delay_values),
            valid_mask=tuple(group_delay_valid),
            color="#f59e0b",
        )
        all_group_delay_traces = (*self.group_delay_plot.traces, group_delay_trace)
        self.group_delay_plot.set_traces(all_group_delay_traces)
        group_delay_samples = [
            value for item in self.group_delay_plot.visible_traces
            for value, valid in zip(item.y_values, item.valid_mask, strict=True) if valid
        ]
        if group_delay_samples:
            delay_min, delay_max = min(group_delay_samples), max(group_delay_samples)
            delay_padding = max((delay_max - delay_min) * 0.08, 0.01)
            self.group_delay_plot.set_ranges(
                (20.0, 20_000.0),
                (delay_min - delay_padding, delay_max + delay_padding),
                remember=True,
            )
        impulse_time_ms = np.asarray(result.impulse_time_seconds, dtype=np.float64) * 1000.0
        impulse_values = np.asarray(result.impulse_response, dtype=np.float64)
        impulse_valid = np.isfinite(impulse_time_ms) & np.isfinite(impulse_values)
        if impulse_time_ms.size >= 2 and np.count_nonzero(impulse_valid) >= 2:
            impulse_trace = XYTrace(
                label=f"{label} — IR",
                x_values=tuple(impulse_time_ms),
                y_values=tuple(impulse_values),
                valid_mask=tuple(impulse_valid),
                color="#4ade80",
            )
            all_impulse_traces = (*self.impulse_plot.traces, impulse_trace)
            self.impulse_plot.set_traces(all_impulse_traces)
            visible_impulse_traces = self.impulse_plot.visible_traces
            all_times = [
                value for item in visible_impulse_traces
                for value, valid in zip(item.x_values, item.valid_mask, strict=True) if valid
            ]
            all_amplitudes = [
                value for item in visible_impulse_traces
                for value, valid in zip(item.y_values, item.valid_mask, strict=True) if valid
            ]
            if all_times and all_amplitudes:
                x_min, x_max = min(all_times), max(all_times)
                y_min, y_max = min(all_amplitudes), max(all_amplitudes)
                y_padding = max((y_max - y_min) * 0.08, 1e-9)
                y_low, y_high = y_min - y_padding, y_max + y_padding
                self.impulse_plot.set_ranges(
                    (x_min, x_max), (y_low, y_high),
                    x_ticks=tuple((float(value), f"{value:.2f}") for value in np.linspace(x_min, x_max, 6)),
                    y_ticks=tuple((float(value), f"{value:.3g}") for value in np.linspace(y_low, y_high, 5)),
                )
        valid_count = int(np.count_nonzero(valid_mask))
        total_count = int(valid_mask.size)
        phase_count = int(np.count_nonzero(phase_valid & np.isfinite(phase_degrees)))
        self.analysis_quality_label.setText(
            f"Sweep: валидные точки АЧХ {valid_count}/{total_count}; "
            f"валидные точки фазы {phase_count}/{total_count}; "
            f"задержка прихода {result.arrival_delay_ms:.3f} ms; "
            f"дрейф тактовой частоты {result.clock_drift_ppm:.1f} ppm; "
            f"достоверность onset {result.arrival_onset_confidence_db:.1f} dB."
        )

    def _build_measurements_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(5)
        heading = QLabel("Измерения")
        heading.setObjectName("pageTitle")
        subtitle = QLabel("USB-микрофон · выход воспроизведения · калибровка · MMM / Sweep")
        subtitle.setObjectName("muted")
        layout.addWidget(heading)
        layout.addWidget(subtitle)
        device_panel = QWidget()
        device_layout = QHBoxLayout(device_panel)
        device_layout.setContentsMargins(0, 0, 0, 0)
        device_layout.addWidget(QLabel("USB-микрофон:"))
        self.usb_microphone_combo = QComboBox()
        self.usb_microphone_combo.setObjectName("usbMicrophoneCombo")
        self.usb_microphone_combo.setMinimumWidth(170)
        device_layout.addWidget(self.usb_microphone_combo, 1)
        device_layout.addWidget(QLabel("Выход на DSP:"))
        self.audio_output_combo = QComboBox()
        self.audio_output_combo.setObjectName("audioOutputCombo")
        self.audio_output_combo.setMinimumWidth(170)
        device_layout.addWidget(self.audio_output_combo, 1)
        self.refresh_audio_devices_button = QPushButton("Обновить")
        self.refresh_audio_devices_button.setObjectName("refreshAudioDevicesButton")
        device_layout.addWidget(self.refresh_audio_devices_button)
        layout.addWidget(device_panel)
        self.audio_devices_detail_label = QLabel(
            "Обнаружение USB-микрофонов и выходов ещё не выполнено; аудиопотоки не подключены до запуска MMM/Sweep."
        )
        self.audio_devices_detail_label.setObjectName("muted")
        self.audio_devices_detail_label.setWordWrap(True)
        # Expand only when raw discovery diagnostics need to be shown; keep the normal
        # measurement workspace compact.
        self.audio_devices_detail_label.setMaximumHeight(34)
        layout.addWidget(self.audio_devices_detail_label)
        calibration_panel = QWidget()
        calibration_layout = QHBoxLayout(calibration_panel)
        calibration_layout.setContentsMargins(0, 0, 0, 0)
        calibration_layout.addWidget(QLabel("Ориентация микрофона:"))
        self.calibration_orientation_combo = QComboBox()
        self.calibration_orientation_combo.setObjectName("microphoneCalibrationOrientation")
        self.calibration_orientation_combo.addItem("0° (по оси)", "0deg")
        self.calibration_orientation_combo.addItem("90° (под углом)", "90deg")
        calibration_layout.addWidget(self.calibration_orientation_combo)
        self.select_calibration_button = QPushButton("Назначить файл калибровки…")
        self.select_calibration_button.setObjectName("selectMicrophoneCalibrationButton")
        self.select_calibration_button.setEnabled(self._calibration_store is not None)
        calibration_layout.addWidget(self.select_calibration_button)
        self.microphone_calibration_detail_label = QLabel("Калибровка не назначена для выбранного USB-микрофона.")
        self.microphone_calibration_detail_label.setObjectName("muted")
        self.microphone_calibration_detail_label.setWordWrap(True)
        self.microphone_calibration_detail_label.setMaximumHeight(34)
        calibration_layout.addWidget(self.microphone_calibration_detail_label, 1)
        layout.addWidget(calibration_panel)
        preflight_panel = QWidget()
        preflight_layout = QVBoxLayout(preflight_panel)
        preflight_layout.setContentsMargins(0, 0, 0, 0)
        preflight_layout.setSpacing(3)
        preflight_controls = QHBoxLayout()
        preflight_controls.setContentsMargins(0, 0, 0, 0)
        preflight_controls.setSpacing(5)
        preflight_controls.addWidget(QLabel("Режим:"))
        self.measurement_mode_combo = QComboBox()
        self.measurement_mode_combo.setObjectName("measurementModeCombo")
        self.measurement_mode_combo.addItem("MMM · периодический розовый шум", "mmm")
        self.measurement_mode_combo.addItem("Sweep · логарифмический свип", "sweep")
        preflight_controls.addWidget(self.measurement_mode_combo)
        self.measurement_speaker_label = QLabel("Измеряемый динамик:")
        self.measurement_speaker_combo = QComboBox()
        self.measurement_speaker_combo.setObjectName("measurementSpeakerCombo")
        self.measurement_speaker_combo.setMinimumWidth(210)
        self.measurement_speaker_combo.setToolTip(
            "Выбор динамика задаёт класс усреднения и полосу нормализации MMM. "
            "Он не переключает DSP-маршрутизацию."
        )
        self.measurement_preflight_button = QPushButton("Проверить совместимость")
        self.measurement_preflight_button.setObjectName("measurementPreflightButton")
        preflight_controls.addWidget(self.measurement_preflight_button)
        self.run_acoustic_preflight_button = QPushButton("Автонастройка уровней и проверка тракта")
        self.run_acoustic_preflight_button.setObjectName("runAcousticPreflightButton")
        preflight_controls.addWidget(self.run_acoustic_preflight_button)
        preflight_controls.addStretch(1)
        preflight_layout.addLayout(preflight_controls)
        speaker_controls = QHBoxLayout()
        speaker_controls.setContentsMargins(0, 0, 0, 0)
        speaker_controls.addWidget(self.measurement_speaker_label)
        speaker_controls.addWidget(self.measurement_speaker_combo, 1)
        preflight_layout.addLayout(speaker_controls)
        self.measurement_speaker_hint = QLabel(
            "Сторона динамика выбирает L/R-канал стереовыхода (центр — L). DSP-выходы программа "
            "пока не переключает: проверьте, что выбранный вход DSP направлен только на этот динамик."
        )
        self.measurement_speaker_hint.setObjectName("muted")
        self.measurement_speaker_hint.setWordWrap(True)
        self.measurement_speaker_hint.setMaximumHeight(34)
        preflight_layout.addWidget(self.measurement_speaker_hint)
        reference_controls = QHBoxLayout()
        reference_controls.setContentsMargins(0, 0, 0, 0)
        self.sweep_reference_speaker_label = QLabel("Опорный динамик Sweep:")
        self.sweep_reference_speaker_combo = QComboBox()
        self.sweep_reference_speaker_combo.setObjectName("sweepReferenceSpeakerCombo")
        self.sweep_reference_speaker_combo.setMinimumWidth(210)
        self.sweep_reference_speaker_combo.setToolTip(
            "Через этот динамик воспроизводится акустический временной маркер Sweep."
        )
        self.new_sweep_session_button = QPushButton("Новая Sweep-сессия")
        self.new_sweep_session_button.clicked.connect(self._start_new_sweep_session)
        self.sweep_reference_speaker_combo.currentIndexChanged.connect(
            self._ensure_sweep_target_differs_from_reference
        )
        reference_controls.addWidget(self.sweep_reference_speaker_label)
        reference_controls.addWidget(self.sweep_reference_speaker_combo, 1)
        reference_controls.addWidget(self.new_sweep_session_button)
        preflight_layout.addLayout(reference_controls)
        self.sweep_session_hint = QLabel(
            "Sweep: микрофон фиксирован. Создавайте новую сессию после перемещения микрофона "
            "или изменения опорного динамика/маршрутизации."
        )
        self.sweep_session_hint.setObjectName("muted")
        self.sweep_session_hint.setWordWrap(True)
        self.sweep_session_hint.setMaximumHeight(34)
        self.sweep_session_hint.setVisible(False)
        preflight_layout.addWidget(self.sweep_session_hint)
        self.measurement_preflight_label = QLabel("MMM и Sweep можно запускать напрямую для проверки оборудования; предварительные проверки носят диагностический характер.")
        self.measurement_preflight_label.setObjectName("muted")
        self.measurement_preflight_label.setWordWrap(True)
        self.measurement_preflight_label.setMaximumHeight(34)
        preflight_layout.addWidget(self.measurement_preflight_label)
        layout.addWidget(preflight_panel)
        run_panel = QWidget()
        run_layout = QHBoxLayout(run_panel)
        run_layout.setContentsMargins(0, 0, 0, 0)
        self.run_mmm_button = QPushButton("Запустить MMM")
        self.run_mmm_button.setObjectName("runMmmButton")
        self.run_sweep_button = QPushButton("Запустить Sweep")
        self.run_sweep_button.setObjectName("runSweepButton")
        self.cancel_measurement_button = QPushButton("Отменить измерение")
        self.cancel_measurement_button.setObjectName("cancelMeasurementButton")
        self.cancel_measurement_button.setEnabled(False)
        run_layout.addWidget(self.run_mmm_button)
        run_layout.addWidget(self.run_sweep_button)
        run_layout.addWidget(self.cancel_measurement_button)
        run_layout.addStretch(1)
        layout.addWidget(run_panel)
        self.measurement_preparation_panel = MeasurementPreparationPanel()
        layout.addWidget(self.measurement_preparation_panel)
        table_title = QLabel("Измерения в текущем проекте")
        table_title.setStyleSheet("font-size: 12pt; font-weight: 650;")
        layout.addWidget(table_title)
        table = QTableWidget(0, 5)
        table.setHorizontalHeaderLabels(
            ["Название", "Тип", "Частота дискретизации", "Отсчёты", "Каналы"]
        )
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.horizontalHeader().setStretchLastSection(True)
        for column, width in enumerate((210, 90, 165, 100)):
            table.setColumnWidth(column, width)
        table.verticalHeader().setDefaultSectionSize(29)
        layout.addWidget(table, 1)
        self.measurements_table = table
        return page

    def _refresh_audio_devices_async(
        self,
        *,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        """Discover audio devices off the GUI thread and apply results on the UI thread."""
        if self._audio_discovery_task is not None and self._audio_discovery_task.is_running:
            if on_finished is not None:
                self._audio_discovery_task.finished.connect(on_finished)
            return
        if self._usb_microphone_port is None or self._audio_output_port is None:
            self._refresh_audio_devices()
            if on_finished is not None:
                on_finished()
            return

        self.refresh_audio_devices_button.setEnabled(False)
        self.audio_status_label.setText("Audio I/O: поиск устройств…")
        self.audio_devices_detail_label.setText(
            "Проверка USB-микрофонов и выходов выполняется в фоновом потоке."
        )

        microphone_port = self._usb_microphone_port
        output_port = self._audio_output_port

        def discover(cancel_event):
            microphones = ()
            raw_inputs = ()
            outputs = ()
            microphone_error = None
            output_error = None
            if not cancel_event.is_set():
                try:
                    list_candidates = getattr(microphone_port, "list_input_candidates", None)
                    if callable(list_candidates):
                        raw_inputs = list_candidates()
                except Exception as exc:
                    microphone_error = f"Raw input enumeration: {type(exc).__name__}: {exc}"
            if not cancel_event.is_set():
                try:
                    microphones = microphone_port.list_microphones()
                except Exception as exc:
                    microphone_error = f"{type(exc).__name__}: {exc}"
            if not cancel_event.is_set():
                try:
                    outputs = output_port.list_outputs()
                except Exception as exc:
                    output_error = f"{type(exc).__name__}: {exc}"
            microphone_diagnostic = None
            if not microphones and not microphone_error and not cancel_event.is_set():
                diagnose = getattr(microphone_port, "diagnose_microphone_discovery", None)
                if callable(diagnose):
                    try:
                        microphone_diagnostic = diagnose()
                    except Exception as exc:
                        microphone_diagnostic = f"{type(exc).__name__}: {exc}"
            return microphones, outputs, microphone_error, output_error, microphone_diagnostic, raw_inputs

        task = MeasurementTask(discover, parent=self)
        self._audio_discovery_task = task
        task.completed.connect(self._apply_audio_device_discovery)
        task.failed.connect(self._audio_device_discovery_failed)
        task.finished.connect(lambda: self._finish_audio_device_discovery(task))
        if on_finished is not None:
            task.finished.connect(on_finished)
        task.start()

    def _finish_audio_device_discovery(self, task: MeasurementTask) -> None:
        if self._audio_discovery_task is task:
            self._audio_discovery_task = None
        self.refresh_audio_devices_button.setEnabled(True)

    def _audio_device_discovery_failed(self, message: str) -> None:
        self.audio_devices_detail_label.setText(
            f"Не удалось завершить обнаружение аудиоустройств: {message}"
        )
        self.audio_status_label.setText("Audio I/O: ошибка обнаружения")

    def _apply_audio_device_discovery(self, result: object) -> None:
        microphones, outputs, microphone_error, output_error, microphone_diagnostic, raw_inputs = result
        self._known_microphones = microphones
        self._known_input_candidates = raw_inputs
        self._known_outputs = outputs
        self._render_audio_device_discovery(
            microphone_error, output_error, microphone_diagnostic, raw_inputs
        )

    def _refresh_audio_devices(self) -> None:
        """Synchronous refresh retained for deterministic callers and tests."""
        self.usb_microphone_combo.clear()
        self.audio_output_combo.clear()
        self._known_microphones = ()
        self._known_input_candidates = ()
        self._known_outputs = ()
        if self._usb_microphone_port is None or self._audio_output_port is None:
            self.audio_devices_detail_label.setText(
                "Windows audio backend недоступен. Проверьте установку desktop audio dependencies."
            )
            self.audio_status_label.setText("Audio I/O: backend недоступен")
            return

        microphone_error = None
        output_error = None
        raw_inputs = ()
        try:
            list_candidates = getattr(self._usb_microphone_port, "list_input_candidates", None)
            if callable(list_candidates):
                raw_inputs = list_candidates()
        except Exception as exc:
            microphone_error = f"Raw input enumeration: {type(exc).__name__}: {exc}"
        self._known_input_candidates = raw_inputs
        try:
            self._known_microphones = self._usb_microphone_port.list_microphones()
        except Exception as exc:
            microphone_error = f"{type(exc).__name__}: {exc}"
        try:
            self._known_outputs = self._audio_output_port.list_outputs()
        except Exception as exc:
            output_error = f"{type(exc).__name__}: {exc}"
        microphone_diagnostic = None
        if not self._known_microphones and not microphone_error:
            diagnose = getattr(self._usb_microphone_port, "diagnose_microphone_discovery", None)
            if callable(diagnose):
                try:
                    microphone_diagnostic = diagnose()
                except Exception as exc:
                    microphone_diagnostic = f"{type(exc).__name__}: {exc}"
        self._render_audio_device_discovery(
            microphone_error, output_error, microphone_diagnostic, raw_inputs
        )

    def _render_audio_device_discovery(
        self, microphone_error, output_error, microphone_diagnostic=None, raw_inputs=()
    ) -> None:
        """Update widgets from completed discovery results; called only on GUI thread."""
        self.usb_microphone_combo.clear()
        self.audio_output_combo.clear()
        microphones = self._known_microphones
        outputs = self._known_outputs
        for device in microphones:
            rates = ", ".join(f"{rate // 1000:g} kHz" for rate in device.sample_rates_hz)
            usb_id = (
                f"USB {device.vendor_id:04X}:{device.product_id:04X}"
                if device.vendor_id is not None and device.product_id is not None
                else "USB device"
            )
            serial = f" · S/N {device.serial_number}" if device.serial_number else ""
            profile = detect_usb_microphone_profile(device)
            profile_label = f" · {profile.display_name}" if profile else " · модель не определена"
            exclusive_label = ""
            if profile is not None:
                exclusive_label = (
                    " · WASAPI Exclusive: OK"
                    if device.exclusive_mode_supported is True
                    else " · WASAPI Exclusive: недоступен"
                    if device.exclusive_mode_supported is False
                    else " · WASAPI Exclusive: не проверен"
                )
            self.usb_microphone_combo.addItem(
                f"{device.name}{profile_label}{exclusive_label} · {usb_id}{serial} · {device.input_channels} ch · {rates}",
                device.device_id,
            )
            self.usb_microphone_combo.setItemData(
                self.usb_microphone_combo.count() - 1,
                device.usb_transport_id,
                Qt.ItemDataRole.ToolTipRole,
            )
        for candidate in raw_inputs:
            # A verified USB microphone is already represented by its trusted
            # descriptor above. Do not append the same physical endpoint again
            # as an unverified PortAudio row: selecting that alias would lose
            # the verified descriptor identity and falsely report "unverified".
            candidate_name = " ".join(candidate.name.casefold().split())
            verified_alias = any(
                any(
                    identity
                    and " ".join(identity.casefold().split()) in candidate_name
                    for identity in (
                        microphone.name,
                        microphone.product,
                        " ".join(
                            value for value in (
                                microphone.manufacturer, microphone.product
                            ) if value
                        ),
                    )
                )
                for microphone in microphones
            )
            if verified_alias:
                continue
            # Discovery and selection are separate from trust/measurement readiness.
            # Never disable a real PortAudio input merely because PnP name matching failed.
            label = (
                f"{candidate.name} · USB не подтверждён · {candidate.host_api} · "
                f"{candidate.input_channels} ch · default {candidate.default_sample_rate_hz} Hz"
            )
            self.usb_microphone_combo.addItem(label, candidate.device_id)
            self.usb_microphone_combo.setItemData(
                self.usb_microphone_combo.count() - 1,
                "PortAudio обнаружил вход. Выбор разрешён; перед измерениями потребуется проверка USB-идентичности, "
                "формата захвата и калибровки.",
                Qt.ItemDataRole.ToolTipRole,
            )
        for device in outputs:
            rates = ", ".join(f"{rate // 1000:g} kHz" for rate in device.sample_rates_hz)
            self.audio_output_combo.addItem(
                f"{device.name} · {device.host_api} · {device.output_channels} ch · {rates}",
                device.device_id,
            )

        detected_profiles = [detect_usb_microphone_profile(device) for device in microphones]
        em01_count = sum(
            profile is not None and profile.profile_id == "eversolo-em-01"
            for profile in detected_profiles
        )
        details = [
            f"USB-микрофонов: {len(microphones)} (Eversolo EM-01: {em01_count}).",
            f"Входов PortAudio: {len(raw_inputs)} (включая неподтверждённые).",
            f"Выходов воспроизведения: {len(outputs)}.",
        ]
        if microphone_error:
            details.append(f"Ошибка обнаружения микрофона: {microphone_error}")
        if microphone_diagnostic:
            details.append("Диагностика необнаруженного входа:")
            self.audio_devices_detail_label.setToolTip(microphone_diagnostic)
            self.audio_devices_detail_label.setMaximumHeight(180)
        else:
            self.audio_devices_detail_label.setToolTip("")
            self.audio_devices_detail_label.setMaximumHeight(34)
        if output_error:
            details.append(f"Ошибка обнаружения выхода: {output_error}")
        if not microphone_error:
            details.append(
                "Для EM-01 требуется моно 24 бит / 48 кГц через WASAPI Exclusive; "
                "остальные USB-микрофоны показывают проверенные драйвером режимы."
            )
        details.append("Обнаружение не открывает аудиопотоки.")
        visible_details = " ".join(details)
        if microphone_diagnostic:
            visible_details += "\\n" + microphone_diagnostic
        self.audio_devices_detail_label.setText(visible_details)
        self.audio_status_label.setText(
            f"USB mic: {len(microphones)} · raw inputs: {len(raw_inputs)} · Audio out: {len(outputs)}"
            if not microphone_error and not output_error
            else "Audio I/O: частичная ошибка обнаружения"
        )
        self.audio_status_label.setToolTip(
            "Обнаружение завершено. Аудиопотоки открываются только при старте MMM или Sweep; "
            "статус обнаружения не подтверждает акустическую точность."
        )
        self._update_calibration_status()
        self._update_measurement_preparation_environment()

    def _selected_input_candidate(self):
        """Return the selected raw endpoint without treating it as a verified mic."""
        selected_id = self.usb_microphone_combo.currentData()
        if not selected_id:
            return None
        return next(
            (item for item in self._known_input_candidates if item.device_id == selected_id),
            None,
        )

    def _selected_microphone_descriptor(self):
        if self._usb_microphone_port is None:
            return None
        selected_id = self.usb_microphone_combo.currentData()
        if not selected_id:
            return None
        return next(
            (item for item in self._known_microphones if item.device_id == selected_id),
            None,
        )

    def _update_calibration_status(self, *_args: object) -> None:
        self.measurement_preparation_panel.invalidate_acoustic_preflight()
        self.measurement_preparation_panel.invalidate_format_compatibility()
        self._selected_calibration = None
        self._selected_microphone = self._selected_microphone_descriptor()
        if self._selected_microphone is None:
            candidate = self._selected_input_candidate()
            message = (
                "Вход выбран, но USB-идентичность пока не подтверждена. Калибровка и измерения заблокированы до проверки устройства."
                if candidate is not None
                else "Выберите USB-микрофон."
            )
        elif self._calibration_store is None:
            message = "Хранилище калибровок не подключено."
        elif not self._selected_microphone.serial_number:
            message = (
                "Калибровка не назначена: Windows не предоставила проверенный USB-серийный номер; "
                "автоматическая привязка к этому устройству заблокирована."
            )
        else:
            orientation = self.calibration_orientation_combo.currentData()
            try:
                resolved = self._calibration_store.resolve(
                    self._selected_microphone, orientation
                )
            except (OSError, ValueError) as exc:
                message = f"Ошибка назначенной калибровки: {exc}"
                self.calibration_status_label.setText("Калибровка: ошибка")
                self.microphone_calibration_detail_label.setText(message)
                self.select_calibration_button.setEnabled(
                    bool(self._selected_microphone.serial_number)
                )
                return
            if resolved is None:
                message = (
                    f"Для {orientation} файл не назначен. Автоматическое применение по одной лишь модели запрещено."
                )
            else:
                self._selected_calibration = resolved
                assignment = resolved.assignment
                profile = detect_usb_microphone_profile(self._selected_microphone)
                expected_low = profile.frequency_low_hz if profile else assignment.minimum_frequency_hz
                expected_high = profile.frequency_high_hz if profile else assignment.maximum_frequency_hz
                coverage = (
                    "полный диапазон профиля"
                    if assignment.minimum_frequency_hz <= expected_low
                    and assignment.maximum_frequency_hz >= expected_high
                    else "неполный диапазон — вне файла коррекция не применяется"
                )
                message = (
                    f"{Path(assignment.file_path).name} · SHA-256 проверен · "
                    f"{assignment.minimum_frequency_hz:g}–{assignment.maximum_frequency_hz:g} Hz · {coverage}. "
                    "Калибровка применяется к анализу MMM/Sweep в пределах частотного диапазона файла."
                )
        self.microphone_calibration_detail_label.setText(message)
        if self._selected_calibration is None:
            self.calibration_status_label.setText("Калибровка: не назначена")
        else:
            self.calibration_status_label.setText("Калибровка: назначена")
        self.select_calibration_button.setEnabled(
            self._calibration_store is not None
            and self._selected_microphone is not None
            and bool(self._selected_microphone.serial_number)
        )
        self._update_measurement_preparation_environment()

    def _on_measurement_mode_changed(self, *_args: object) -> None:
        mode = self.measurement_mode_combo.currentData()
        task_running = self._measurement_task is not None and self._measurement_task.is_running
        is_sweep = mode == "sweep"
        self.measurement_speaker_label.setEnabled(
            mode in ("mmm", "sweep") and not task_running
        )
        self.measurement_speaker_combo.setEnabled(
            mode in ("mmm", "sweep") and not task_running
        )
        self.sweep_reference_speaker_label.setVisible(is_sweep)
        self.sweep_reference_speaker_combo.setVisible(is_sweep)
        self.new_sweep_session_button.setVisible(is_sweep)
        self.sweep_reference_speaker_label.setEnabled(is_sweep and not task_running)
        self.sweep_reference_speaker_combo.setEnabled(is_sweep and not task_running)
        self.new_sweep_session_button.setEnabled(is_sweep and not task_running)
        self.sweep_session_hint.setVisible(is_sweep)
        if is_sweep:
            self._ensure_sweep_target_differs_from_reference()
        self.measurement_speaker_hint.setText(
            "Сторона выбранного динамика выбирает L/R-канал стереовыхода (центр — L). "
            "DSP-выходы программа не переключает; проверьте маршрутизацию выбранного входа."
            if mode == "mmm"
            else
            "Выбранный динамик — объект Sweep. Направьте sweep-вход DSP на него, а маркерный "
            "вход — на выбранный опорный динамик. DSP-выходы программа не переключает."
        )
        self.measurement_preparation_panel.set_mode(mode)
        self._update_measurement_preparation_environment()
        self.measurement_preflight_label.setText(
            "Режим изменён. Подтверждения предыдущего режима сброшены; выполните новую подготовку."
        )

    def _update_measurement_preparation_environment(self) -> None:
        microphone = self._selected_microphone_descriptor()
        self.measurement_preparation_panel.set_environment(
            usb_microphone_selected=microphone is not None,
            calibration_verified=self._selected_calibration is not None,
        )

    def _on_output_device_changed(self, *_args: object) -> None:
        self.measurement_preparation_panel.invalidate_acoustic_preflight()
        self.measurement_preparation_panel.invalidate_format_compatibility()
        self._update_measurement_preparation_environment()

    def _run_acoustic_preflight(self) -> None:
        if self._acoustic_preflight_task is not None and self._acoustic_preflight_task.is_running:
            return
        microphone = self._selected_microphone_descriptor()
        output_id = self.audio_output_combo.currentData()
        output = next((item for item in self._known_outputs if item.device_id == output_id), None)
        if microphone is None or output is None:
            QMessageBox.warning(
                self, "Акустический preflight",
                "Сначала выберите обнаруженный USB-микрофон и выход, подключённый к DSP.",
            )
            return
        if self._selected_calibration is None:
            QMessageBox.warning(
                self, "Акустический preflight",
                "Сначала назначьте калибровочный файл выбранному USB-микрофону и ориентации.",
            )
            return
        profile = detect_usb_microphone_profile(microphone)
        common_rates = sorted(
            set(microphone.sample_rates_hz).intersection(output.sample_rates_hz)
        )
        preferred_rate = profile.native_sample_rate_hz if profile is not None else 48_000
        if preferred_rate not in common_rates:
            preferred_rate = next(
                (rate for rate in (48_000, 44_100, 96_000, 88_200) if rate in common_rates),
                common_rates[-1] if common_rates else 0,
            )
        if preferred_rate < 8_000:
            QMessageBox.warning(
                self, "Акустический preflight",
                "У выбранного USB-микрофона и выхода нет общей поддерживаемой частоты дискретизации.",
            )
            return
        output_channels = min(2, output.output_channels)
        orientation_key = self.calibration_orientation_combo.currentData()
        orientation_degrees = {"0deg": 0, "90deg": 90}.get(orientation_key)
        if orientation_degrees is None:
            QMessageBox.warning(
                self, "Акустический preflight",
                "Неизвестная ориентация калибровки USB-микрофона.",
            )
            return
        calibration_hash = self._selected_calibration.assignment.sha256
        accepted = QMessageBox.question(
            self,
            "Проверка акустического тракта",
            "Будет выполнена запись фонового шума, затем по очереди воспроизведётся "
            "Программа запишет фон, затем автоматически подберёт уровень периодического розового шума "
            "для каждого выходного канала (старт −30 dBFS, безопасный диапазон −48…−12 dBFS). "
            "Меняется только цифровой уровень тестового сигнала. Громкость Windows, DSP и усилителя "
            "не изменяется; аппаратное усиление USB-микрофона не меняется. Установите заранее "
            "безопасную громкость, остановите музыку и не трогайте регуляторы до завершения. Продолжить?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if accepted is not QMessageBox.StandardButton.Yes:
            return

        self.measurement_preparation_panel.invalidate_acoustic_preflight()
        microphone_port = self._usb_microphone_port
        output_port = self._audio_output_port

        def operation(cancel_event):
            def run_probe(channel: int, level_dbfs: float):
                if cancel_event.is_set():
                    raise RuntimeError("Автонастройка уровня отменена.")
                session = OpenMeasurementAudioSession(
                    microphone_port, output_port
                ).execute(
                    microphone_id=microphone.device_id,
                    output_id=output.device_id,
                    sample_rate_hz=preferred_rate,
                    microphone_channel=0,
                    output_channels=output_channels,
                    block_size_frames=1_024,
                )
                try:
                    return RunAcousticPreflight().execute(
                        session,
                        active_output_channel=channel,
                        analog_gain_db=None,
                        calibration_file_sha256=calibration_hash,
                        orientation_degrees=orientation_degrees,
                        background_duration_seconds=5.0,
                        active_duration_seconds=8.0,
                        probe_level_dbfs=level_dbfs,
                        required_margin_db=30.0,
                        working_band_hz=(20.0, min(20_000.0, preferred_rate / 2.0)),
                        block_size_frames=1_024,
                        segment_length_samples=65_536,
                        hop_length_samples=32_768,
                        reject_clipping=False,
                    )
                finally:
                    session.close()

            return AutoLevelSetup().execute(tuple(range(output_channels)), run_probe)

        self.run_acoustic_preflight_button.setEnabled(False)
        self.run_acoustic_preflight_button.setText("Выполняется акустический тест…")
        self.usb_microphone_combo.setEnabled(False)
        self.audio_output_combo.setEnabled(False)
        self.measurement_preflight_button.setEnabled(False)
        self.measurement_mode_combo.setEnabled(False)
        self.calibration_orientation_combo.setEnabled(False)
        self.select_calibration_button.setEnabled(False)
        self.refresh_audio_devices_button.setEnabled(False)
        self._acoustic_preflight_task = MeasurementTask(operation, parent=self)
        self._acoustic_preflight_task.completed.connect(self._on_acoustic_preflight_completed)
        self._acoustic_preflight_task.failed.connect(self._on_acoustic_preflight_failed)
        self._acoustic_preflight_task.finished.connect(self._on_acoustic_preflight_finished)
        self._acoustic_preflight_task.start()

    def _on_acoustic_preflight_completed(self, results: object) -> None:
        if not isinstance(results, AutoLevelSetupResult):
            self._on_acoustic_preflight_failed("Получен неизвестный формат результата Auto Level Setup.")
            return
        passed = results.passed
        details = [
            (
                f"канал {item.output_channel + 1}: PASS, тест {item.playback_level_dbfs:g} dBFS, "
                f"пик записи {item.recording_peak_dbfs:g} dBFS, RMS {item.recording_rms_dbfs:g} dBFS, "
                f"запас {item.headroom_db:.1f} dB, SNR-полосы "
                f"{item.valid_snr_bands}/{item.total_snr_bands}, попыток {item.attempts}"
            )
            for item in results.channels
        ]
        summary = (
            "Auto Level Setup пройден. Уровень тестового сигнала подобран отдельно для каждого "
            "выходного канала. Аппаратное усиление микрофона не обнаружено/не изменялось. "
            "Подтвердите ниже, что сигнал слышен из нужных динамиков. "
            + " ".join(details)
            if passed
            else "Auto Level Setup не пройден. " + " ".join(details)
        )
        self.measurement_preparation_panel.set_acoustic_preflight(passed, summary)
        self._update_measurement_preparation_environment()
        self.measurement_preflight_label.setText(summary)

    def _on_acoustic_preflight_failed(self, message: str) -> None:
        self.measurement_preparation_panel.set_acoustic_preflight(
            False, f"Акустический preflight завершился ошибкой: {message}"
        )
        self.measurement_preflight_label.setText(
            f"Акустический preflight не пройден: {message}"
        )

    def _on_acoustic_preflight_finished(self) -> None:
        self.run_acoustic_preflight_button.setEnabled(True)
        self.run_acoustic_preflight_button.setText("Повторить Auto Level Setup")
        self.usb_microphone_combo.setEnabled(True)
        self.audio_output_combo.setEnabled(True)
        self.measurement_preflight_button.setEnabled(True)
        self.measurement_mode_combo.setEnabled(True)
        self.calibration_orientation_combo.setEnabled(True)
        self.select_calibration_button.setEnabled(
            self._calibration_store is not None
            and self._selected_microphone is not None
            and bool(self._selected_microphone.serial_number)
        )
        self.refresh_audio_devices_button.setEnabled(True)

    def _check_measurement_compatibility(self) -> None:
        microphone = self._selected_microphone_descriptor()
        output_id = self.audio_output_combo.currentData()
        output = next((item for item in self._known_outputs if item.device_id == output_id), None)
        if microphone is None or output is None:
            self.measurement_preparation_panel.set_format_compatibility(False)
            self.measurement_preflight_label.setText(
                "Выберите обнаруженный USB-микрофон и выход воспроизведения."
            )
            return
        mode = self.measurement_mode_combo.currentData()
        calibration_range = (
            (
                self._selected_calibration.assignment.minimum_frequency_hz,
                self._selected_calibration.assignment.maximum_frequency_hz,
            )
            if self._selected_calibration is not None else None
        )
        if mode == "mmm":
            report = validate_mmm_compatibility(
                microphone, output, MmmSettings(),
                calibration_loaded=self._selected_calibration is not None,
                calibration_range_hz=calibration_range,
            )
        else:
            report = validate_sweep_compatibility(
                microphone, output, SweepSettings(),
                calibration_loaded=self._selected_calibration is not None,
                calibration_range_hz=calibration_range,
            )
        details = list(report.errors) + list(report.warnings)
        if report.errors:
            headline = "Формат несовместим — измерение запускать нельзя."
        elif report.warnings:
            headline = "Формат совместим, но есть предупреждения."
        else:
            headline = "Формат совместим."
        self.measurement_preparation_panel.set_format_compatibility(not report.errors)
        self.measurement_preflight_label.setText(
            headline + (" " + " ".join(details) if details else "")
            + " Потоки ещё не открыты; уровни, синхронизация и фактический захват не проверены."
        )
        self.audio_devices_detail_label.setToolTip(
            "Предварительная проверка формата не заменяет проверку уровней и аппаратный тест."
        )

    def _start_measurement_run(self, mode: str) -> None:
        """Run the real USB acquisition path; readiness checklists are advisory only."""
        if (
            (self._measurement_task is not None and self._measurement_task.is_running)
            or (self._acoustic_preflight_task is not None and self._acoustic_preflight_task.is_running)
        ):
            return
        microphone = self._selected_microphone_descriptor()
        output_id = self.audio_output_combo.currentData()
        output = next((item for item in self._known_outputs if item.device_id == output_id), None)
        if microphone is None or output is None:
            QMessageBox.warning(
                self, "Измерение",
                "Для аппаратного теста выберите обнаруженный USB-микрофон и выход воспроизведения. "
                "Если микрофон не появился в списке, обновите устройства и проверьте USB-подключение/драйвер.",
            )
            return
        profile = detect_usb_microphone_profile(microphone)
        common_rates = sorted(set(microphone.sample_rates_hz).intersection(output.sample_rates_hz))
        preferred_rate = profile.native_sample_rate_hz if profile is not None else 48_000
        if preferred_rate not in common_rates:
            preferred_rate = next((rate for rate in (48_000, 44_100, 96_000, 88_200) if rate in common_rates), 0)
        required_outputs = 2 if mode == "sweep" else min(2, output.output_channels)
        if preferred_rate < 8_000 or output.output_channels < required_outputs:
            QMessageBox.warning(
                self, "Измерение",
                f"Невозможно открыть тракт: нет общей частоты дискретизации или недостаточно выходных каналов. "
                f"Микрофон: {microphone.sample_rates_hz}; выход: {output.sample_rates_hz}, "
                f"каналов: {output.output_channels}.",
            )
            return
        if mode == "sweep":
            accepted = QMessageBox.question(
                self, "Запуск Sweep",
                "Sweep воспроизводит свип по выбранному sweep-каналу и акустический маркер по противоположному. "
                "Направьте sweep-вход DSP на выбранный измеряемый динамик, а marker-вход — на выбранный "
                "опорный динамик. Жёстко закрепите микрофон в одной точке и не перемещайте его до завершения "
                "серии; после перемещения создайте новую Sweep-сессию. Убедитесь, что громкость безопасна. "
                "Программная DSP-маршрутизация не выполняется. Продолжить?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
        else:
            accepted = QMessageBox.question(
                self, "Запуск MMM",
                "MMM воспроизводит периодический розовый шум. Во время записи плавно перемещайте USB-микрофон "
                "в зоне головы слушателя, проходя область обоих ушей. Убедитесь, что громкость безопасна. "
                "Перед активным сигналом автоматически записывается фон; затем проверяется запас SNR не менее "
                "30 dB во всех рабочих полосах. Если проверка не пройдёт, исходная запись сохранится, "
                "но АЧХ не будет принята. Калибровка и отдельная проверка маршрутизации не обязательны. "
                "Продолжить?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
        if accepted is not QMessageBox.StandardButton.Yes:
            return

        microphone_port, output_port = self._usb_microphone_port, self._audio_output_port
        microphone_id, output_device_id = microphone.device_id, output.device_id
        orientation = {"0deg": 0, "90deg": 90}.get(self.calibration_orientation_combo.currentData())
        selected_calibration = self._selected_calibration
        calibration_curve = selected_calibration.curve if selected_calibration is not None else None
        calibration_hash = (
            selected_calibration.assignment.sha256 if selected_calibration is not None else None
        )
        speaker_key = self.measurement_speaker_combo.currentData()
        speaker_selection = self._measurement_speaker_options.get(speaker_key)
        if speaker_selection is not None:
            (
                speaker_id,
                speaker_class,
                speaker_name,
                speaker_hpf_hz,
                speaker_lpf_hz,
                speaker_side,
            ) = speaker_selection
        else:
            speaker_id, speaker_class, speaker_name = None, "fullrange", "fullrange"
            speaker_hpf_hz, speaker_lpf_hz, speaker_side = None, None, None
        active_output_channel = 1 if speaker_side == "right" else 0
        reference_speaker_id: str | None = None
        reference_speaker_name = "Правый выход"
        reference_side = "right"
        marker_channel = 1
        sweep_channel = 0
        timing_reference_id: str | None = None
        timing_session_id: str | None = None
        if mode == "sweep":
            reference_key = self.sweep_reference_speaker_combo.currentData()
            reference_selection = self._sweep_reference_speaker_options.get(reference_key)
            if reference_selection is not None:
                reference_speaker_id, reference_speaker_name, reference_side = reference_selection
            if speaker_id is not None and speaker_id == reference_speaker_id:
                QMessageBox.warning(
                    self,
                    "Sweep: неверная маршрутизация",
                    "Измеряемый и опорный динамики должны быть разными. "
                    "Выберите другой измеряемый динамик или другой опорный динамик.",
                )
                return
            marker_channel = 1 if reference_side == "right" else 0
            sweep_channel = 1 - marker_channel
            if reference_speaker_id is not None:
                timing_reference_id = (
                    f"{output_device_id}:marker-channel:{marker_channel}:speaker:{reference_speaker_id}"
                )
                session_context = (
                    output_device_id,
                    microphone_id,
                    0,
                    calibration_hash,
                    orientation,
                    preferred_rate,
                    reference_speaker_id,
                    marker_channel,
                    sweep_channel,
                )
                timing_session_id = self._sweep_session_for_context(session_context)
                self.sweep_session_hint.setText(
                    f"Текущая сессия {timing_session_id[:8]}… · опорный динамик: "
                    f"{reference_speaker_name} · маркерный канал: {marker_channel + 1}. "
                    "Не перемещайте микрофон до завершения серии."
                )
            else:
                timing_reference_id = None
                timing_session_id = None
                self._sweep_session_id = None
                self._sweep_session_context = None
                self.sweep_session_hint.setText(
                    "Опорный динамик не привязан к конфигурации проекта. Sweep сохранится, "
                    "но фазовое согласование с другими замерами будет недоступно."
                )

        def operation(cancel_event):
            if cancel_event.is_set():
                raise CancelledError("Измерение отменено до открытия аудиопотоков.")
            session = OpenMeasurementAudioSession(microphone_port, output_port).execute(
                microphone_id=microphone_id,
                output_id=output_device_id,
                sample_rate_hz=preferred_rate,
                microphone_channel=0,
                output_channels=required_outputs,
                block_size_frames=1_024,
            )
            try:
                if cancel_event.is_set():
                    raise CancelledError("Измерение отменено после открытия аудиопотоков.")
                if mode == "mmm":
                    settings = MmmSettings(
                        acquisition=MeasurementSettings(
                            sample_rate_hz=preferred_rate,
                            output_channel=active_output_channel,
                        ),
                        duration_seconds=10.0,
                        segment_length_samples=65_536,
                        hop_length_samples=4_096,
                        window_type="rectangular",
                    )
                    measured = RunMmmMeasurement().execute(
                        session,
                        settings,
                        calibration=calibration_curve,
                        speaker_class=speaker_class,
                        active_output_channel=active_output_channel,
                        block_size_frames=1_024,
                        analog_gain_db=None,
                        calibration_file_sha256=calibration_hash,
                        orientation_degrees=orientation,
                        required_noise_margin_db=30.0,
                        speaker_acoustic_hpf_hz=speaker_hpf_hz,
                        speaker_acoustic_lpf_hz=speaker_lpf_hz,
                        cancel_event=cancel_event,
                    )
                    return {
                        "mode": "mmm",
                        "acquisition": measured.acquisition,
                        "analysis": measured.analysis,
                        "analysis_error": measured.analysis_error,
                        "noise_preflight_result": measured.noise_preflight_result,
                        "working_band_hz": measured.working_band_hz,
                        "speaker_id": speaker_id,
                        "speaker_class": speaker_class,
                        "speaker_name": speaker_name,
                        "speaker_acoustic_hpf_hz": speaker_hpf_hz,
                        "speaker_acoustic_lpf_hz": speaker_lpf_hz,
                        "speaker_side": speaker_side,
                        "active_output_channel": active_output_channel,
                    }
                settings = SweepSettings(
                    sample_rate_hz=preferred_rate,
                    sweep_channel=sweep_channel,
                    end_frequency_hz=min(20_000.0, preferred_rate * 0.45),
                    marker_end_hz=min(12_000.0, preferred_rate * 0.40),
                )
                stimulus = CreateSweepStimulus().execute(settings)
                acquisition = RunSweepAcquisition().execute(
                    session, stimulus,
                    block_size_frames=1_024,
                    active_output_channels=(0, 1),
                    cancel_event=cancel_event,
                )
                try:
                    analysis = AnalyzeAcquiredSweep().execute(
                        acquisition, stimulus,
                        timing_reference_id=timing_reference_id,
                        timing_session_id=timing_session_id,
                        calibration=calibration_curve,
                    )
                    return {
                        "mode": "sweep",
                        "acquisition": acquisition,
                        "analysis": analysis,
                        "timing_reference_id": timing_reference_id,
                        "timing_session_id": timing_session_id,
                        "calibration_file_sha256": calibration_hash,
                        "orientation_degrees": orientation,
                        "speaker_id": speaker_id,
                        "speaker_name": speaker_name,
                        "speaker_class": speaker_class,
                        "speaker_side": speaker_side,
                        "reference_speaker_id": reference_speaker_id,
                        "reference_speaker_name": reference_speaker_name,
                        "reference_side": reference_side,
                        "marker_channel": marker_channel,
                        "sweep_channel": sweep_channel,
                    }
                except (ValueError, RuntimeError) as exc:
                    return {
                        "mode": "sweep",
                        "acquisition": acquisition,
                        "analysis_error": str(exc),
                        "timing_reference_id": timing_reference_id,
                        "timing_session_id": timing_session_id,
                        "calibration_file_sha256": calibration_hash,
                        "orientation_degrees": orientation,
                        "speaker_id": speaker_id,
                        "speaker_name": speaker_name,
                        "speaker_class": speaker_class,
                        "speaker_side": speaker_side,
                        "reference_speaker_id": reference_speaker_id,
                        "reference_speaker_name": reference_speaker_name,
                        "reference_side": reference_side,
                        "marker_channel": marker_channel,
                        "sweep_channel": sweep_channel,
                    }
            finally:
                session.close()

        self.cancel_measurement_button.setEnabled(False)
        for control in (
            self.run_mmm_button, self.run_sweep_button, self.run_acoustic_preflight_button,
            self.usb_microphone_combo, self.audio_output_combo, self.refresh_audio_devices_button,
            self.measurement_mode_combo, self.measurement_speaker_label,
            self.measurement_speaker_combo, self.sweep_reference_speaker_label,
            self.sweep_reference_speaker_combo, self.new_sweep_session_button,
            self.calibration_orientation_combo, self.select_calibration_button,
            self.measurement_preflight_button,
        ):
            control.setEnabled(False)
        self.measurement_preflight_label.setText(f"Выполняется реальный USB-захват {mode.upper()}…")
        self._measurement_task = MeasurementTask(operation, parent=self)
        self._measurement_task.completed.connect(self._on_measurement_run_completed)
        self._measurement_task.failed.connect(self._on_measurement_run_failed)
        self._measurement_task.cancelled.connect(self._on_measurement_run_cancelled)
        self._measurement_task.finished.connect(self._on_measurement_run_finished)
        self.cancel_measurement_button.setEnabled(True)
        self._measurement_task.start()

    def _on_measurement_run_completed(self, result: object) -> None:
        if not isinstance(result, dict) or "acquisition" not in result:
            self._on_measurement_run_failed("Получен неизвестный формат результата измерения.")
            return
        acquisition = result["acquisition"]
        mode = result.get("mode", "unknown")
        if mode == "mmm":
            speaker_id = result.get("speaker_id")
            speaker_class = result.get("speaker_class", "fullrange")
            speaker_name = result.get("speaker_name", "fullrange")
            analysis = result.get("analysis")
            noise_preflight_result = result.get("noise_preflight_result")
            source_id = self._register_acquired_measurement(
                name=f"MMM — {speaker_name} — исходная запись",
                kind="mmm",
                sample_rate_hz=acquisition.sample_rate_hz,
                samples=acquisition.measured_samples,
                microphone_device_id=acquisition.microphone_device_id,
                output_device_id=acquisition.output_device_id,
                microphone_channel=acquisition.microphone_channel,
                output_channel=acquisition.active_output_channel,
                calibration_file_sha256=acquisition.calibration_file_sha256,
                orientation_degrees=acquisition.orientation_degrees,
                analog_gain_db=acquisition.analog_gain_db,
                capture_metrics=acquisition.capture_level_metrics,
                capture_block_count=acquisition.capture_block_count,
                first_adc_frame_index=acquisition.measured_first_frame_index,
                stimulus_sha256=acquisition.periodic_stimulus_sha256,
                analysis_metadata={
                    "format": "awavesq.mmm-acquisition.v1",
                    "speaker_id": speaker_id,
                    "speaker_class": speaker_class,
                    "speaker_name": speaker_name,
                    "speaker_acoustic_hpf_hz": result.get("speaker_acoustic_hpf_hz"),
                    "speaker_acoustic_lpf_hz": result.get("speaker_acoustic_lpf_hz"),
                    "speaker_side": result.get("speaker_side"),
                    "active_output_channel": result.get("active_output_channel"),
                    "analysis_status": "accepted" if analysis is not None else "rejected",
                    "analysis_error": result.get("analysis_error"),
                    "working_band_hz": [float(x) for x in result["working_band_hz"]],
                    "normalization_band_hz": (
                        [float(x) for x in analysis.normalization_band_hz]
                        if analysis is not None else None
                    ),
                },
            )
            metrics = acquisition.capture_level_metrics
            if analysis is not None:
                if not isinstance(noise_preflight_result, NoisePreflightResult):
                    self._on_measurement_run_failed(
                        "MMM analysis was returned without its required noise-preflight evidence."
                    )
                    return
                self._persist_mmm_analysis(
                    source_id,
                    acquisition.sample_rate_hz,
                    analysis,
                    noise_preflight_result=noise_preflight_result,
                    speaker_id=speaker_id,
                    speaker_class=speaker_class,
                    speaker_name=speaker_name,
                )
                self.display_mmm_result(analysis)
                self.navigation.setCurrentRow(2)
            summary = (
                f"MMM: USB-захват завершён. {acquisition.sample_rate_hz} Hz, "
                f"{acquisition.measured_samples.size} отсчётов, пик {metrics.peak_dbfs:.1f} dBFS, "
                f"RMS {metrics.rms_dbfs:.1f} dBFS, запас {metrics.headroom_db:.1f} dB. "
            )
            if analysis is not None:
                summary += (
                    f"Динамик: {speaker_name} ({speaker_class}). "
                    f"АЧХ рассчитана: {analysis.frequencies_hz.size} частотных точек. "
                    f"SNR gate пройден: {noise_preflight_result.valid_band_count}/"
                    f"{noise_preflight_result.total_band_count} полос, порог "
                    f"{noise_preflight_result.required_margin_db:g} dB."
                )
            else:
                summary += "Исходная запись добавлена в проект, но анализ отклонён: " + result.get("analysis_error", "неизвестная причина")
        else:
            speaker_name = result.get("speaker_name", "Не выбран")
            reference_speaker_name = result.get("reference_speaker_name", "Правый выход")
            timing_session_id = result.get("timing_session_id")
            source_id = self._register_acquired_measurement(
                name=f"Sweep — {speaker_name} — исходная запись",
                kind="sweep",
                sample_rate_hz=acquisition.sample_rate_hz,
                samples=acquisition.recording_samples,
                timing_reference_id=result.get("timing_reference_id"),
                timing_session_id=timing_session_id,
                microphone_device_id=acquisition.microphone_device_id,
                output_device_id=acquisition.output_device_id,
                microphone_channel=acquisition.microphone_channel,
                output_channel=result.get("sweep_channel"),
                calibration_file_sha256=result.get("calibration_file_sha256"),
                orientation_degrees=result.get("orientation_degrees"),
                capture_metrics=acquisition.capture_level_metrics,
                capture_block_count=acquisition.capture_block_count,
                first_adc_frame_index=acquisition.measured_first_frame_index,
                stimulus_sha256=acquisition.stimulus_sha256,
                analysis_metadata={
                    "format": "awavesq.sweep-acquisition.v1",
                    "measured_speaker_id": result.get("speaker_id"),
                    "measured_speaker_name": speaker_name,
                    "reference_speaker_id": result.get("reference_speaker_id"),
                    "reference_speaker_name": reference_speaker_name,
                    "reference_side": result.get("reference_side"),
                    "reference_identity_verified": result.get("reference_speaker_id") is not None,
                    "marker_channel": result.get("marker_channel"),
                    "sweep_channel": result.get("sweep_channel"),
                    "timing_reference_id": result.get("timing_reference_id"),
                    "timing_session_id": timing_session_id,
                    "analysis_status": "accepted" if result.get("analysis") is not None else "rejected",
                    "analysis_error": result.get("analysis_error"),
                },
            )
            analysis = result.get("analysis")
            metrics = acquisition.capture_level_metrics
            if analysis is not None:
                self._persist_sweep_analysis(
                    source_id,
                    acquisition.sample_rate_hz,
                    analysis,
                    measured_speaker_id=result.get("speaker_id"),
                    measured_speaker_name=speaker_name,
                    reference_speaker_id=result.get("reference_speaker_id"),
                    reference_speaker_name=reference_speaker_name,
                    marker_channel=result.get("marker_channel"),
                    sweep_channel=result.get("sweep_channel"),
                )
                self.display_sweep_result(analysis)
                self.navigation.setCurrentRow(2)
                self._register_acquired_measurement(
                    name="Sweep — импульсная характеристика",
                    kind="impulse",
                    sample_rate_hz=acquisition.sample_rate_hz,
                    samples=np.column_stack((analysis.impulse_time_seconds, analysis.impulse_response)),
                    source_measurement_id=source_id,
                    data_role="sweep_impulse",
                    timing_reference_id=result.get("timing_reference_id"),
                    timing_session_id=timing_session_id,
                    output_channel=result.get("sweep_channel"),
                    analysis_metadata={
                        "format": "awavesq.sweep-impulse.v1",
                        "arrival_delay_ms": float(analysis.arrival_delay_ms),
                        "peak_arrival_delay_ms": (
                            float(analysis.peak_arrival_delay_ms)
                            if analysis.peak_arrival_delay_ms is not None else None
                        ),
                        "onset_confidence_db": float(analysis.arrival_onset_confidence_db),
                        "measured_speaker_id": result.get("speaker_id"),
                        "measured_speaker_name": speaker_name,
                        "reference_speaker_id": result.get("reference_speaker_id"),
                        "reference_speaker_name": reference_speaker_name,
                        "reference_identity_verified": result.get("reference_speaker_id") is not None,
                        "marker_channel": result.get("marker_channel"),
                        "sweep_channel": result.get("sweep_channel"),
                        "timing_reference_id": result.get("timing_reference_id"),
                        "timing_session_id": timing_session_id,
                        "time_column": "time_seconds",
                        "amplitude_column": "impulse_response",
                    },
                    microphone_device_id=acquisition.microphone_device_id,
                    output_device_id=acquisition.output_device_id,
                    microphone_channel=acquisition.microphone_channel,
                    calibration_file_sha256=result.get("calibration_file_sha256"),
                    orientation_degrees=result.get("orientation_degrees"),
                )
            session_label = (
                str(timing_session_id)[:8] if timing_session_id is not None
                else "без подтверждённой фазовой сессии"
            )
            summary = (
                f"Sweep: USB-захват завершён. {acquisition.sample_rate_hz} Hz, "
                f"{acquisition.recording_samples.size} отсчётов, пик {metrics.peak_dbfs:.1f} dBFS, "
                f"RMS {metrics.rms_dbfs:.1f} dBFS, запас {metrics.headroom_db:.1f} dB. "
            )
            if analysis is not None:
                summary += (
                    f"Динамик: {speaker_name}; опора: {reference_speaker_name}; "
                    f"сессия {session_label}. "
                    f"IR рассчитана: {analysis.impulse_response.size} отсчётов; "
                    f"clock drift {analysis.clock_drift_ppm:.1f} ppm."
                )
            else:
                summary += (
                    f"Динамик: {speaker_name}; опора: {reference_speaker_name}; "
                    f"сессия {session_label}. Исходная запись добавлена, "
                    "анализ отклонён: " + result.get("analysis_error", "неизвестная причина")
                )
        self.measurement_preflight_label.setText(summary)
        QMessageBox.information(self, "Результат измерения", summary)

    def _register_acquired_measurement(
        self,
        *,
        name: str,
        kind: str,
        sample_rate_hz: int,
        samples: np.ndarray,
        timing_reference_id: str | None = None,
        timing_session_id: str | None = None,
        microphone_device_id: str | None = None,
        output_device_id: str | None = None,
        microphone_channel: int | None = None,
        output_channel: int | None = None,
        calibration_file_sha256: str | None = None,
        orientation_degrees: int | None = None,
        analog_gain_db: float | None = None,
        capture_metrics: object | None = None,
        capture_block_count: int | None = None,
        first_adc_frame_index: int | None = None,
        stimulus_sha256: str | None = None,
        source_measurement_id: str | None = None,
        data_role: str | None = None,
        analysis_metadata: dict[str, object] | None = None,
    ) -> str:
        """Attach immutable raw or derived numeric arrays to the active project."""
        values = np.asarray(samples, dtype=np.float64)
        if values.ndim not in (1, 2) or values.shape[0] < 1 or not np.isfinite(values).all():
            raise ValueError("A persisted measurement must be a finite, non-empty 1D or 2D array.")
        channel_count = 1 if values.ndim == 1 else int(values.shape[1])
        if channel_count < 1:
            raise ValueError("A persisted measurement must contain at least one data column.")
        if self._project is None:
            self._project = Project(name="Измерения")
        measurement_id = str(uuid4())
        record = ProjectMeasurement(
            measurement_id=measurement_id,
            name=name,
            kind=kind,
            sample_rate_hz=sample_rate_hz,
            sample_count=int(values.shape[0]),
            channel_count=channel_count,
            timing_reference_id=timing_reference_id,
            timing_session_id=timing_session_id,
            microphone_device_id=microphone_device_id,
            output_device_id=output_device_id,
            microphone_channel=microphone_channel,
            output_channel=output_channel,
            calibration_file_sha256=calibration_file_sha256,
            orientation_degrees=orientation_degrees,
            analog_gain_db=analog_gain_db,
            peak_dbfs=getattr(capture_metrics, "peak_dbfs", None),
            rms_dbfs=getattr(capture_metrics, "rms_dbfs", None),
            headroom_db=getattr(capture_metrics, "headroom_db", None),
            clipped_sample_count=getattr(capture_metrics, "clipped_sample_count", None),
            near_clipping_sample_count=getattr(capture_metrics, "near_clipping_sample_count", None),
            capture_block_count=capture_block_count,
            first_adc_frame_index=first_adc_frame_index,
            stimulus_sha256=stimulus_sha256,
            source_measurement_id=source_measurement_id,
            data_role=data_role,
            analysis_metadata_json=(
                json.dumps(analysis_metadata, ensure_ascii=False, allow_nan=False, sort_keys=True)
                if analysis_metadata is not None else None
            ),
        )
        stored = np.array(values, dtype=np.float64, copy=True)
        stored.setflags(write=False)
        self._measurement_arrays[measurement_id] = stored
        self._project = replace(
            self._project,
            modified_at=datetime.now(UTC).isoformat(),
            measurements=(*self._project.measurements, record),
        )
        self._project_session.set_active_project(self._project)
        self._dirty = True
        self._refresh()
        return measurement_id

    def _persist_mmm_analysis(
        self,
        source_id: str,
        sample_rate_hz: int,
        result: MmmAnalysisResult,
        *,
        noise_preflight_result: NoisePreflightResult | None = None,
        speaker_id: str | None = None,
        speaker_class: str = "fullrange",
        speaker_name: str | None = None,
    ) -> str:
        """Persist calibrated MMM response, masks and quality diagnostics."""
        valid = np.asarray(result.valid_mask, dtype=bool)
        coherence_valid = np.asarray(result.coherence_valid_mask, dtype=bool)
        values = np.column_stack((
            result.frequencies_hz,
            np.nan_to_num(result.raw_response_db, nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(result.normalized_response_db, nan=0.0, posinf=0.0, neginf=0.0),
            valid.astype(np.float64),
            np.nan_to_num(result.temporal_coherence, nan=0.0, posinf=0.0, neginf=0.0),
            coherence_valid.astype(np.float64),
            np.asarray(result.resolution_confidence, dtype=np.float64),
        ))
        diagnostics = {
            "format": "awavesq.mmm-analysis.v1",
            "segments_averaged": int(result.segments_averaged),
            "effective_averages": float(result.effective_averages),
            "input_clipped_fraction": float(result.input_clipped_fraction),
            "reference_clipped_fraction": float(result.reference_clipped_fraction),
            "response_fft_bin_spacing_hz": float(result.response_fft_bin_spacing_hz),
            "normalization_band_hz": [float(x) for x in result.normalization_band_hz],
            "quality_fft_bin_spacing_hz": float(result.quality_fft_bin_spacing_hz),
            "resolution_limited_below_hz": float(result.resolution_limited_below_hz),
            "speaker_id": speaker_id,
            "speaker_class": speaker_class,
            "speaker_name": speaker_name,
            "frequency_columns": [
                "frequency_hz", "raw_response_db", "normalized_response_db", "valid",
                "temporal_coherence", "coherence_valid", "resolution_confidence",
            ],
        }
        if noise_preflight_result is not None:
            noise = noise_preflight_result.analysis
            diagnostics["noise_preflight"] = {
                "passed": bool(noise_preflight_result.passed),
                "required_margin_db": float(noise_preflight_result.required_margin_db),
                "working_band_hz": [float(x) for x in noise_preflight_result.working_band_hz],
                "valid_band_count": int(noise_preflight_result.valid_band_count),
                "total_band_count": int(noise_preflight_result.total_band_count),
                "failed_center_frequencies_hz": [
                    float(x) for x in noise_preflight_result.failed_center_frequencies_hz
                ],
                "center_frequencies_hz": [
                    float(x) for x in noise.center_frequencies_hz
                ],
                "margin_db": [
                    float(x) if np.isfinite(x) else None for x in noise.margin_db
                ],
                "valid_mask": [bool(x) for x in noise.valid_mask],
                "passed_mask": [bool(x) for x in noise.passed_mask],
            }
        return self._register_acquired_measurement(
            name="MMM — рассчитанная АЧХ и качество",
            kind="response",
            sample_rate_hz=sample_rate_hz,
            samples=values,
            source_measurement_id=source_id,
            data_role="mmm_analysis",
            analysis_metadata=diagnostics,
        )

    def _persist_sweep_analysis(
        self,
        source_id: str,
        sample_rate_hz: int,
        result: SweepAnalysis,
        *,
        measured_speaker_id: str | None = None,
        measured_speaker_name: str | None = None,
        reference_speaker_id: str | None = None,
        reference_speaker_name: str | None = None,
        marker_channel: int | None = None,
        sweep_channel: int | None = None,
    ) -> str:
        """Persist Sweep magnitude, phase, group delay and validity masks."""
        magnitude_valid = (
            np.asarray(result.magnitude_valid_mask, dtype=bool)
            if result.magnitude_valid_mask is not None
            else np.isfinite(result.magnitude_db)
        )
        phase_valid = (
            np.asarray(result.phase_valid_mask, dtype=bool)
            if result.phase_valid_mask is not None
            else np.isfinite(result.phase_rad)
        )
        group_delay_valid = np.asarray(result.group_delay_valid_mask, dtype=bool)
        values = np.column_stack((
            result.frequencies_hz,
            np.nan_to_num(result.magnitude_db, nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(result.phase_rad, nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(result.group_delay_ms, nan=0.0, posinf=0.0, neginf=0.0),
            magnitude_valid.astype(np.float64),
            phase_valid.astype(np.float64),
            group_delay_valid.astype(np.float64),
        ))
        diagnostics = {
            "format": "awavesq.sweep-analysis.v1",
            "arrival_delay_ms": float(result.arrival_delay_ms),
            "clock_drift_ppm": float(result.clock_drift_ppm),
            "arrival_onset_confidence_db": float(result.arrival_onset_confidence_db),
            "peak_arrival_delay_ms": (
                float(result.peak_arrival_delay_ms) if result.peak_arrival_delay_ms is not None else None
            ),
            "timing_reference_id": result.timing_reference_id,
            "timing_session_id": result.timing_session_id,
            "measured_speaker_id": measured_speaker_id,
            "measured_speaker_name": measured_speaker_name,
            "reference_speaker_id": reference_speaker_id,
            "reference_speaker_name": reference_speaker_name,
            "reference_identity_verified": reference_speaker_id is not None,
            "marker_channel": marker_channel,
            "sweep_channel": sweep_channel,
            "frequency_columns": [
                "frequency_hz", "magnitude_db", "phase_rad", "group_delay_ms",
                "magnitude_valid", "phase_valid", "group_delay_valid",
            ],
        }
        return self._register_acquired_measurement(
            name="Sweep — АЧХ, фаза и групповая задержка",
            kind="response",
            sample_rate_hz=sample_rate_hz,
            samples=values,
            source_measurement_id=source_id,
            data_role="sweep_analysis",
            timing_reference_id=result.timing_reference_id,
            timing_session_id=result.timing_session_id,
            output_channel=sweep_channel,
            analysis_metadata=diagnostics,
        )

    def _on_measurement_run_failed(self, message: str) -> None:
        self.measurement_preflight_label.setText(f"Измерение завершилось ошибкой: {message}")
        QMessageBox.warning(self, "Ошибка измерения", message)

    def _cancel_measurement_run(self) -> None:
        task = self._measurement_task
        if task is None or not task.is_running:
            return
        task.cancel()
        self.cancel_measurement_button.setEnabled(False)
        self.measurement_preflight_label.setText(
            "Запрошена отмена измерения. Ожидается безопасная остановка аудиопотоков…"
        )

    def _on_measurement_run_cancelled(self) -> None:
        self.measurement_preflight_label.setText("Измерение отменено. Аудиопотоки закрываются.")

    def _on_measurement_run_finished(self) -> None:
        self.cancel_measurement_button.setEnabled(False)
        for control in (
            self.run_mmm_button, self.run_sweep_button, self.run_acoustic_preflight_button,
            self.usb_microphone_combo, self.audio_output_combo, self.refresh_audio_devices_button,
            self.measurement_mode_combo, self.calibration_orientation_combo,
            self.measurement_preflight_button,
        ):
            control.setEnabled(True)
        self.select_calibration_button.setEnabled(
            self._calibration_store is not None
            and self._selected_microphone is not None
            and bool(self._selected_microphone.serial_number)
        )
        mode = self.measurement_mode_combo.currentData()
        self.measurement_speaker_label.setEnabled(mode in ("mmm", "sweep"))
        self.measurement_speaker_combo.setEnabled(mode in ("mmm", "sweep"))
        self.sweep_reference_speaker_label.setVisible(mode == "sweep")
        self.sweep_reference_speaker_combo.setVisible(mode == "sweep")
        self.new_sweep_session_button.setVisible(mode == "sweep")
        self.sweep_reference_speaker_label.setEnabled(mode == "sweep")
        self.sweep_reference_speaker_combo.setEnabled(mode == "sweep")
        self.new_sweep_session_button.setEnabled(mode == "sweep")

    def _start_new_sweep_session(self) -> None:
        self._sweep_session_id = None
        self._sweep_session_context = None
        self.sweep_session_hint.setText(
            "Будет создана новая Sweep-сессия. Микрофон должен оставаться неподвижным "
            "на протяжении всех замеров этой серии."
        )

    def _sweep_session_for_context(self, context: tuple[object, ...]) -> str:
        if self._sweep_session_id is None or self._sweep_session_context != context:
            self._sweep_session_id = str(uuid4())
            self._sweep_session_context = context
        return self._sweep_session_id

    def _ensure_sweep_target_differs_from_reference(self, *_args: object) -> None:
        if self.measurement_mode_combo.currentData() != "sweep":
            return
        reference_key = self.sweep_reference_speaker_combo.currentData()
        reference = self._sweep_reference_speaker_options.get(reference_key)
        reference_id = reference[0] if reference is not None else None
        if reference_id is None:
            return
        selected_key = self.measurement_speaker_combo.currentData()
        selected = self._measurement_speaker_options.get(selected_key)
        if selected is None or selected[0] != reference_id:
            return
        for index in range(self.measurement_speaker_combo.count()):
            candidate_key = self.measurement_speaker_combo.itemData(index)
            candidate = self._measurement_speaker_options.get(candidate_key)
            if candidate is not None and candidate[0] is not None and candidate[0] != reference_id:
                self.measurement_speaker_combo.setCurrentIndex(index)
                return

    def _select_microphone_calibration(self) -> None:
        microphone = self._selected_microphone_descriptor()
        if microphone is None or self._calibration_store is None:
            return
        if not microphone.serial_number:
            QMessageBox.warning(
                self, "Калибровка микрофона",
                "Windows не предоставила проверенный серийный номер USB-устройства. "
                "Автоматическая привязка файла небезопасна."
            )
            return
        filename, _ = QFileDialog.getOpenFileName(
            self, "Выбрать файл калибровки микрофона", "",
            "Файлы калибровки (*.txt *.csv *.frd);;Все файлы (*.*)",
        )
        if not filename:
            return
        orientation = self.calibration_orientation_combo.currentData()
        try:
            assignment = self._calibration_store.register(
                microphone, orientation, filename
            )
        except Exception as exc:
            QMessageBox.critical(
                self, "Не удалось назначить калибровку",
                f"{type(exc).__name__}: {exc}",
            )
            return
        QMessageBox.information(
            self, "Калибровка назначена",
            f"Файл привязан к {microphone.name}, S/N {microphone.serial_number}, "
            f"ориентация {orientation}. SHA-256: {assignment.sha256[:16]}…",
        )
        self._update_calibration_status()

    def selected_audio_device_ids(self) -> tuple[str | None, str | None]:
        """Return currently selected device IDs without opening audio streams."""
        return (
            self.usb_microphone_combo.currentData(),
            self.audio_output_combo.currentData(),
        )

    def _on_navigation_changed(self, page_index: int) -> None:
        """Create a secondary workspace only when the user first opens it."""
        self._ensure_workspace_page(page_index)
        self.pages.setCurrentIndex(page_index)
        self._update_inspector(page_index)

    def _ensure_workspace_page(self, page_index: int) -> None:
        builder = self._lazy_page_builders.pop(page_index, None)
        if builder is None:
            return
        try:
            page = builder()
        except Exception as exc:
            page = QWidget()
            layout = QVBoxLayout(page)
            title = QLabel("Раздел временно недоступен")
            title.setObjectName("pageTitle")
            detail = QLabel(f"Не удалось открыть раздел: {type(exc).__name__}")
            detail.setWordWrap(True)
            layout.addWidget(title)
            layout.addWidget(detail)
            layout.addStretch(1)
        old_page = self.pages.widget(page_index)
        if old_page is not None:
            self.pages.removeWidget(old_page)
        self.pages.insertWidget(page_index, page)
        if old_page is not None:
            old_page.deleteLater()
        # A project may have been opened before this page existed. Refresh
        # newly created project-backed widgets from the current aggregate.
        self._refresh()

    def _build_eq_export_page(self) -> QWidget:
        from awavesq.ui.dsp_eq_export_panel import DspEqExportPanel

        self.dsp_eq_export_panel = DspEqExportPanel()
        return self.dsp_eq_export_panel

    @staticmethod
    def _build_crossover_alignment_page() -> QWidget:
        from awavesq.ui.workspace_pages import build_workspace_page

        return build_workspace_page(
            "Сведение полос",
            "Согласование соседних полос по комплексной сумме, фазе и времени.",
            (
                ("Кроссоверы", "HPF/LPF и акустические склоны измеренных полос.", "Редактор кроссоверов не подключён"),
                ("Временное выравнивание", "Задержка 0–15 мс и проверка общей временной опоры.", "Оптимизатор ещё не подключён"),
                ("Фазовая коррекция", "Полярность, All-Pass и фазовая ротация 0–360° с шагом 6°.", "Кандидаты не рассчитываются в UI"),
                ("Сумма полос", "Комплексная сумма и оценка результата в области перекрытия.", "Нужны совместимые Sweep-измерения"),
            ),
            empty_title="Нет совместимой пары измерений",
            empty_description="Для фазового сведения нужны достоверные фазовые данные и совпадающие идентификаторы временной опоры и сессии.",
        )

    def _build_dsp_configuration_page(self) -> QWidget:
        page = QWidget()
        root = QVBoxLayout(page)
        root.setContentsMargins(20, 18, 20, 20)
        root.setSpacing(12)
        heading = QLabel("Конфигурация аудиосистемы")
        heading.setObjectName("pageTitle")
        root.addWidget(heading)
        project = self._project
        configuration = project.system_configuration if project is not None else None
        if configuration is None:
            message = QLabel("Конфигурация не задана. Создайте проект и назначьте каналы DSP.")
            message.setObjectName("muted")
            message.setWordWrap(True)
            root.addWidget(message)
            table = QTableWidget(0, 5)
            table.setHorizontalHeaderLabels(
                ("Динамик", "Тип", "Расположение", "Выходы", "Акустические границы")
            )
            table.verticalHeader().setVisible(False)
            table.setAlternatingRowColors(True)
            table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            table.horizontalHeader().setStretchLastSection(True)
            root.addWidget(table, 1)
            self.profiles_table = table
            self.dsp_configuration_table = table
            return page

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
        rows = [SpeakerRow(*item) for item in definitions]
        speakers = {(item.position, item.side): item for item in configuration.speakers}
        for row in rows:
            speaker = speakers.get((row.position, row.side))
            row.enabled.setChecked(speaker is not None and speaker.enabled)
            if speaker is None:
                continue
            row.speaker_id = speaker.speaker_id
            row.speaker_type.setCurrentIndex(row.speaker_type.findData(speaker.speaker_type))
            row.channel1.setValue(speaker.dsp_channel_ids[0])
            if len(speaker.dsp_channel_ids) == 2:
                row.channel2_enabled.setChecked(True)
                row.channel2.setValue(speaker.dsp_channel_ids[1])
            for enabled, control, alignment, slope, crossover in (
                (row.hpf_enabled, row.hpf, row.hpf_alignment, row.hpf_slope, speaker.acoustic_hpf),
                (row.lpf_enabled, row.lpf, row.lpf_alignment, row.lpf_slope, speaker.acoustic_lpf),
            ):
                enabled.setChecked(crossover is not None)
                if crossover is not None:
                    control.setValue(crossover.frequency_hz)
                    alignment.setCurrentIndex(alignment.findData(crossover.alignment))
                    slope.setCurrentIndex(slope.findData(crossover.slope_db_oct))
        vehicle = VehicleLayout(lambda position, side: self._select_dsp_speaker(position, side))
        vehicle.setMinimumHeight(390)
        vehicle.set_rows(rows)
        root.addWidget(vehicle, 1)

        summary = QLabel(
            f"DSP: {configuration.dsp_channel_count} каналов  ·  "
            f"Назначено: {len(configuration.used_dsp_channels)}  ·  "
            f"Свободно: {configuration.unused_channel_count}"
        )
        summary.setObjectName("muted")
        root.addWidget(summary)
        table = QTableWidget(0, 5)
        table.setHorizontalHeaderLabels(("Динамик", "Тип", "Расположение", "Выходы", "Акустические границы"))
        table.verticalHeader().setVisible(False)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.horizontalHeader().setStretchLastSection(True)
        for column, width in enumerate((210, 105, 165, 120)):
            table.setColumnWidth(column, width)
        table.verticalHeader().setDefaultSectionSize(29)
        labels = {
            SpeakerType.FULLRANGE: "fullrange", SpeakerType.TWEETER: "tweeter",
            SpeakerType.MIDBASS: "midbass", SpeakerType.COAXIAL: "coaxial",
            SpeakerType.SUBWOOFER: "subwoofer",
        }
        for speaker in configuration.speakers:
            if not speaker.enabled:
                continue
            row_index = table.rowCount()
            table.insertRow(row_index)
            position = {
                SpeakerPosition.FRONT_PILLAR: "Передняя стойка",
                SpeakerPosition.FRONT_DOOR: "Передняя дверь",
                SpeakerPosition.REAR_DOOR: "Задняя дверь",
                SpeakerPosition.TRUNK: "Багажник",
            }[speaker.position]
            side = {SpeakerSide.LEFT: "левая", SpeakerSide.RIGHT: "правая", SpeakerSide.CENTER: "центр"}[speaker.side]
            boundaries = []
            if speaker.acoustic_hpf is not None:
                boundaries.append(f"HPF {speaker.acoustic_hpf.frequency_hz:g} Гц")
            if speaker.acoustic_lpf is not None:
                boundaries.append(f"LPF {speaker.acoustic_lpf.frequency_hz:g} Гц")
            values = (
                speaker.name, labels[speaker.speaker_type], f"{position}, {side}",
                " / ".join(f"ch{channel}" for channel in speaker.dsp_channel_ids),
                " · ".join(boundaries) if boundaries else "не заданы",
            )
            for column, value in enumerate(values):
                table.setItem(row_index, column, QTableWidgetItem(value))
        root.addWidget(table, 1)
        target = next((item for item in project.target_curves
                       if item.target_curve_id == configuration.target_curve_id), None)
        target_label = QLabel(
            f"Целевая кривая: {target.name} · {len(target.frequencies_hz)} точек"
            if target is not None else "Целевая кривая не найдена"
        )
        target_label.setObjectName("muted")
        root.addWidget(target_label)
        edit = QPushButton("Изменить конфигурацию…")
        edit.clicked.connect(self._edit_system_configuration)
        root.addWidget(edit)
        self.dsp_configuration_vehicle = vehicle
        self.dsp_configuration_rows = rows
        self.dsp_configuration_table = table
        self.profiles_table = table
        return page

    def _select_dsp_speaker(self, position, side) -> None:
        if not hasattr(self, "dsp_configuration_table"):
            return
        configuration = self._project.system_configuration if self._project is not None else None
        if configuration is None:
            return
        speaker = next((item for item in configuration.speakers
                        if item.position is position and item.side is side and item.enabled), None)
        if speaker is not None:
            self.inspector_heading.setText(speaker.name)
            channels = " / ".join(f"ch{item}" for item in speaker.dsp_channel_ids)
            self.inspector_description.setText(
                f"{speaker.speaker_type.value} · {channels}. "
                "Акустические HPF/LPF отображаются отдельно от цифровых фильтров."
            )

    def _edit_system_configuration(self) -> None:
        if self._project is None or self._project.system_configuration is None:
            return
        configuration = self._project.system_configuration
        target = next((item for item in self._project.target_curves
                       if item.target_curve_id == configuration.target_curve_id), None)
        dialog = SystemConfigurationDialog(
            self, initial_configuration=configuration, initial_target_curve=target
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        curves = tuple(
            dialog.target_curve if item.target_curve_id == dialog.target_curve.target_curve_id else item
            for item in self._project.target_curves
        )
        if not any(item.target_curve_id == dialog.target_curve.target_curve_id for item in curves):
            curves += (dialog.target_curve,)
        updated = replace(
            self._project, system_configuration=dialog.configuration, target_curves=curves,
            modified_at=datetime.now(UTC).isoformat(),
        )
        self._set_project(updated, self._measurement_arrays, self._project_path, dirty=True)
        old_page = self.pages.widget(5)
        new_page = self._build_dsp_configuration_page()
        if old_page is not None:
            self.pages.removeWidget(old_page)
        self.pages.insertWidget(5, new_page)
        if old_page is not None:
            old_page.deleteLater()
        self.pages.setCurrentIndex(5)

    def _build_table_page(self, heading: str, columns: tuple[str, ...]) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        title = QLabel(heading)
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        table = QTableWidget(0, len(columns))
        table.setHorizontalHeaderLabels(list(columns))
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(table, 1)
        if heading == "Измерения":
            self.measurements_table = table
        elif heading == "DSP-профили":
            self.profiles_table = table
        else:
            self.targets_table = table
        return page

    def _build_assistant_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        if self._assistant_service_factory is None:
            title = QLabel("AI-ассистент")
            title.setObjectName("appTitle")
            layout.addWidget(title)
            message = QLabel(
                "Сервис AI-диалога не подключён в этой сборке. На Windows он использует "
                "выбранного облачного провайдера и требует отдельного согласия перед отправкой."
            )
            message.setWordWrap(True)
            message.setAlignment(Qt.AlignmentFlag.AlignTop)
            layout.addWidget(message)
            layout.addStretch(1)
            return page
        try:
            from awavesq.ui.assistant_conversation import AssistantConversationWidget

            self.assistant_widget = AssistantConversationWidget(
                self._assistant_service_factory()
            )
        except Exception as exc:
            title = QLabel("AI-ассистент недоступен")
            title.setObjectName("appTitle")
            message = QLabel(f"Не удалось создать сервис: {type(exc).__name__}")
            message.setWordWrap(True)
            layout.addWidget(title)
            layout.addWidget(message)
            layout.addStretch(1)
            self.assistant_widget = None
            return page
        layout.addWidget(self.assistant_widget)
        return page

    @property
    def active_project(self) -> Project | None:
        return self._project

    @property
    def project_path(self) -> Path | None:
        return self._project_path

    def _new_project_dialog(self) -> None:
        name, accepted = QInputDialog.getText(self, "Новый проект", "Название проекта:")
        if not accepted:
            return
        if not name.strip():
            QMessageBox.warning(self, "AwaveSQ", "Название проекта не может быть пустым.")
            return
        if not self._confirm_discard_changes():
            return
        configuration_dialog = SystemConfigurationDialog(self)
        if configuration_dialog.exec() != QDialog.DialogCode.Accepted:
            return
        project = Project(
            name=name.strip(),
            target_curves=(configuration_dialog.target_curve,),
            system_configuration=configuration_dialog.configuration,
        )
        self._set_project(project, {}, None, dirty=True)

    def _open_dialog(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Открыть проект", "", "AwaveSQ project (*.awavesq)"
        )
        if filename and self._confirm_discard_changes():
            self._open_from_path(Path(filename))

    def _open_from_path(self, path: Path) -> bool:
        try:
            project, arrays = self._storage.load(path)
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось открыть проект", str(exc))
            return False
        self._set_project(project, arrays, path, dirty=False)
        return True

    def _save_dialog(self) -> None:
        if self._project is None:
            QMessageBox.information(self, "AwaveSQ", "Сначала создайте или откройте проект.")
            return
        path = self._project_path
        if path is None:
            filename, _ = QFileDialog.getSaveFileName(
                self,
                "Сохранить проект",
                f"{self._project.name}.awavesq",
                "AwaveSQ project (*.awavesq)",
            )
            if not filename:
                return
            path = Path(filename)
            if path.suffix.lower() != ".awavesq":
                path = path.with_suffix(".awavesq")
        if self._save_to_path(path):
            self.status.setText(f"Сохранено: {path}")

    def _save_to_path(self, path: Path) -> bool:
        if self._project is None:
            return False
        try:
            self._storage.save(self._project, self._measurement_arrays, path)
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось сохранить проект", str(exc))
            return False
        self._project_path = path
        self._dirty = False
        self._refresh()
        return True

    def _set_project(
        self,
        project: Project,
        arrays: dict[str, np.ndarray],
        path: Path | None,
        *,
        dirty: bool = False,
    ) -> None:
        self._project = project
        self._project_session.set_active_project(project)
        self._measurement_arrays = arrays
        self._project_path = path
        self._dirty = dirty
        self._refresh()
        self._restore_saved_analysis_view()

    def _restore_saved_analysis_view(self) -> None:
        """Rebuild analysis plots and diagnostics solely from persisted project arrays."""
        if self._project is None:
            return
        traces = []
        phase_traces = []
        group_delay_traces = []
        impulse_traces = []
        summaries = []
        display_name_counts: dict[str, int] = {}
        self.analysis_plot.set_traces(())
        self.phase_plot.set_traces(())
        self.group_delay_plot.set_traces(())
        self.impulse_plot.set_traces(())
        for record in self._project.measurements:
            if record.data_role not in {"mmm_analysis", "sweep_analysis", "sweep_impulse"}:
                continue
            values = self._measurement_arrays.get(record.measurement_id)
            if values is None or values.ndim != 2 or not record.analysis_metadata_json:
                continue
            metadata = json.loads(record.analysis_metadata_json)
            occurrence = display_name_counts.get(record.name, 0) + 1
            display_name_counts[record.name] = occurrence
            display_name = record.name if occurrence == 1 else f"{record.name} ({occurrence})"
            if record.data_role == "mmm_analysis" and values.shape[1] == 7:
                mask = values[:, 3] > 0.5
                traces.append(FrequencyTrace(
                    label=display_name, frequency_hz=tuple(values[:, 0]),
                    level_db=tuple(values[:, 2]), valid_mask=tuple(mask), color="#55b6f6",
                ))
                summaries.append(
                    f"MMM из проекта: сегментов {metadata['segments_averaged']}; "
                    f"эффективных усреднений {metadata['effective_averages']:.1f}; "
                    f"клиппинг {metadata['input_clipped_fraction'] * 100:.4f}% / "
                    f"{metadata['reference_clipped_fraction'] * 100:.4f}%."
                )
            elif record.data_role == "sweep_analysis" and values.shape[1] == 7:
                mask = values[:, 4] > 0.5
                phase_mask = values[:, 5] > 0.5
                phase_values = np.degrees(values[:, 2])
                phase_plot_valid = _phase_plot_valid_mask(phase_values, phase_mask)
                phase_traces.append(XYTrace(
                    label=f"{display_name} — фаза",
                    x_values=tuple(values[:, 0]),
                    y_values=tuple(phase_values),
                    valid_mask=tuple(phase_plot_valid),
                    color="#a78bfa",
                ))
                traces.append(FrequencyTrace(
                    label=display_name, frequency_hz=tuple(values[:, 0]),
                    level_db=tuple(values[:, 1]), valid_mask=tuple(mask), color="#e3a34b",
                ))
                group_delay_values = values[:, 3]
                group_delay_mask = derive_group_delay_valid_mask(
                    values[:, 0],
                    group_delay_values,
                    phase_valid_mask=phase_mask,
                    candidate_mask=values[:, 6] > 0.5,
                )
                group_delay_traces.append(XYTrace(
                    label=f"{display_name} — групповая задержка",
                    x_values=tuple(values[:, 0]),
                    y_values=tuple(group_delay_values),
                    valid_mask=tuple(group_delay_mask),
                    color="#f59e0b",
                ))
                phase_count = int(np.count_nonzero(values[:, 5] > 0.5))
                group_delay_count = int(np.count_nonzero(group_delay_mask))
                summaries.append(
                    f"Sweep из проекта: задержка {metadata['arrival_delay_ms']:.3f} ms; "
                    f"дрейф {metadata['clock_drift_ppm']:.1f} ppm; "
                    f"onset confidence {metadata['arrival_onset_confidence_db']:.1f} dB; "
                    f"достоверная фаза {phase_count}/{values.shape[0]}; "
                    f"достоверная групповая задержка {group_delay_count}/{values.shape[0]}."
                )
            elif record.data_role == "sweep_impulse" and values.shape[1] == 2:
                time_ms = values[:, 0] * 1000.0
                amplitude = values[:, 1]
                finite = np.isfinite(time_ms) & np.isfinite(amplitude)
                if np.count_nonzero(finite) >= 2:
                    valid_time = time_ms[finite]
                    valid_amplitude = amplitude[finite]
                    x_min, x_max = float(valid_time[0]), float(valid_time[-1])
                    if x_max <= x_min:
                        x_max = x_min + 1e-6
                    y_min, y_max = float(np.min(valid_amplitude)), float(np.max(valid_amplitude))
                    padding = max((y_max - y_min) * 0.08, 1e-9)
                    y_low, y_high = y_min - padding, y_max + padding
                    x_ticks = tuple(
                        (float(value), f"{value:.2f}")
                        for value in np.linspace(x_min, x_max, 6)
                    )
                    y_ticks = tuple(
                        (float(value), f"{value:.3g}")
                        for value in np.linspace(y_low, y_high, 5)
                    )
                    self.impulse_plot.set_ranges(
                        (x_min, x_max), (y_low, y_high), x_ticks=x_ticks, y_ticks=y_ticks
                    )
                    impulse_traces.append(XYTrace(
                        label=display_name,
                        x_values=tuple(time_ms),
                        y_values=tuple(amplitude),
                        valid_mask=tuple(finite),
                        color="#4ade80",
                    ))
                summaries.append(
                    f"IR из проекта: {values.shape[0]} отсчётов; "
                    f"временной диапазон {values[0, 0] * 1000:.3f}…{values[-1, 0] * 1000:.3f} ms; "
                    f"onset {metadata['arrival_delay_ms']:.3f} ms."
                )
        if traces:
            self.analysis_plot.set_traces(tuple(traces))
        if phase_traces:
            self.phase_plot.set_traces(tuple(phase_traces))
            phase_samples = [
                value for trace in self.phase_plot.visible_traces
                for value, valid in zip(trace.y_values, trace.valid_mask, strict=True) if valid
            ]
            if phase_samples:
                phase_min, phase_max = min(phase_samples), max(phase_samples)
                phase_padding = max((phase_max - phase_min) * 0.08, 5.0)
                self.phase_plot.set_ranges(
                    (20.0, 20_000.0),
                    (phase_min - phase_padding, phase_max + phase_padding),
                )
        if group_delay_traces:
            self.group_delay_plot.set_traces(tuple(group_delay_traces))
            group_delay_values = [
                value for trace in self.group_delay_plot.visible_traces
                for value, valid in zip(trace.y_values, trace.valid_mask, strict=True) if valid
            ]
            if group_delay_values:
                delay_min, delay_max = min(group_delay_values), max(group_delay_values)
                delay_padding = max((delay_max - delay_min) * 0.08, 0.01)
                self.group_delay_plot.set_ranges(
                    (20.0, 20_000.0),
                    (delay_min - delay_padding, delay_max + delay_padding),
                )
        if impulse_traces:
            self.impulse_plot.set_traces(tuple(impulse_traces))
            visible_impulse_traces = self.impulse_plot.visible_traces
            all_times = [
                value for trace in visible_impulse_traces
                for value, valid in zip(trace.x_values, trace.valid_mask, strict=True) if valid
            ]
            y_values = [
                value for trace in visible_impulse_traces
                for value, valid in zip(trace.y_values, trace.valid_mask, strict=True) if valid
            ]
            if all_times and y_values:
                x_min, x_max = min(all_times), max(all_times)
                y_min, y_max = min(y_values), max(y_values)
                padding = max((y_max - y_min) * 0.08, 1e-9)
                y_low, y_high = y_min - padding, y_max + padding
                self.impulse_plot.set_ranges(
                    (x_min, x_max), (y_low, y_high),
                    x_ticks=tuple((float(value), f"{value:.2f}") for value in np.linspace(x_min, x_max, 6)),
                    y_ticks=tuple((float(value), f"{value:.3g}") for value in np.linspace(y_low, y_high, 5)),
                )
        if summaries:
            self.analysis_quality_label.setText("\n".join(summaries))

    def _confirm_discard_changes(self) -> bool:
        if not self._dirty:
            return True
        answer = QMessageBox.question(
            self,
            "Несохранённый проект",
            "Текущий проект ещё не сохранён. Продолжить без сохранения?",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer is QMessageBox.StandardButton.Discard

    def _refresh_measurement_speaker_options(self) -> None:
        combo = self.measurement_speaker_combo
        previous = combo.currentData()
        blocked = combo.blockSignals(True)
        combo.clear()
        self._measurement_speaker_options.clear()
        project = self._project
        configuration = project.system_configuration if project is not None else None
        speakers = (
            [speaker for speaker in configuration.speakers if speaker.enabled]
            if configuration is not None else []
        )
        if speakers:
            position_labels = {
                "front_pillar": "стойка",
                "front_door": "передняя дверь",
                "rear_door": "задняя дверь",
                "trunk": "багажник",
            }
            side_labels = {"left": "L", "right": "R", "center": "центр"}
            type_labels = {
                "fullrange": "fullrange",
                "tweeter": "tweeter",
                "midbass": "midbass",
                "coaxial": "coaxial",
                "subwoofer": "subwoofer",
            }
            for speaker in speakers:
                speaker_class = speaker.speaker_type.value
                channels = " / ".join(f"ch{channel}" for channel in speaker.dsp_channel_ids)
                label = (
                    f"{speaker.name} · {position_labels[speaker.position.value]} "
                    f"{side_labels[speaker.side.value]} · {type_labels[speaker_class]} "
                    f"· DSP {channels}"
                )
                key = f"speaker:{speaker.speaker_id}"
                self._measurement_speaker_options[key] = (
                    speaker.speaker_id,
                    speaker_class,
                    speaker.name,
                    speaker.acoustic_hpf.frequency_hz if speaker.acoustic_hpf is not None else None,
                    speaker.acoustic_lpf.frequency_hz if speaker.acoustic_lpf is not None else None,
                    speaker.side.value,
                )
                combo.addItem(label, key)
        else:
            for label, speaker_class in (
                ("fullrange", "fullrange"),
                ("tweeter", "tweeter"),
                ("midbass", "midbass"),
                ("coaxial", "coaxial"),
                ("subwoofer", "subwoofer"),
            ):
                key = f"class:{speaker_class}"
                self._measurement_speaker_options[key] = (
                    None, speaker_class, label, None, None, None
                )
                combo.addItem(f"{label} · класс без конфигурации", key)
        selected_index = combo.findData(previous) if previous is not None else -1
        combo.setCurrentIndex(selected_index if selected_index >= 0 else 0)
        combo.blockSignals(blocked)
        task_running = self._measurement_task is not None and self._measurement_task.is_running
        enabled = self.measurement_mode_combo.currentData() in ("mmm", "sweep") and not task_running
        self.measurement_speaker_label.setEnabled(enabled)
        combo.setEnabled(enabled)
        self._refresh_sweep_reference_speaker_options()

    def _refresh_sweep_reference_speaker_options(self) -> None:
        combo = self.sweep_reference_speaker_combo
        previous = combo.currentData()
        blocked = combo.blockSignals(True)
        combo.clear()
        self._sweep_reference_speaker_options.clear()
        project = self._project
        configuration = project.system_configuration if project is not None else None
        speakers = (
            [
                speaker for speaker in configuration.speakers
                if speaker.enabled and speaker.side.value in ("left", "right")
            ]
            if configuration is not None else []
        )
        preferred_key: str | None = None
        if speakers:
            position_labels = {
                "front_pillar": "стойка",
                "front_door": "передняя дверь",
                "rear_door": "задняя дверь",
                "trunk": "багажник",
            }
            type_labels = {
                "fullrange": "fullrange",
                "tweeter": "tweeter",
                "midbass": "midbass",
                "coaxial": "coaxial",
                "subwoofer": "subwoofer",
            }
            for speaker in speakers:
                channels = " / ".join(f"ch{channel}" for channel in speaker.dsp_channel_ids)
                side_label = "R" if speaker.side.value == "right" else "L"
                label = (
                    f"{speaker.name} · {position_labels[speaker.position.value]} "
                    f"{side_label} · {type_labels[speaker.speaker_type.value]} · DSP {channels}"
                )
                key = f"reference:{speaker.speaker_id}"
                self._sweep_reference_speaker_options[key] = (
                    speaker.speaker_id, speaker.name, speaker.side.value
                )
                combo.addItem(label, key)
                if preferred_key is None and (
                    speaker.side.value == "right"
                    and speaker.position.value == "front_pillar"
                    and speaker.speaker_type.value == "fullrange"
                ):
                    preferred_key = key
            if preferred_key is None:
                preferred_key = next(
                    (
                        key for key, value in self._sweep_reference_speaker_options.items()
                        if value[2] == "right"
                    ),
                    combo.itemData(0),
                )
        else:
            for label, side in (("Правый выход", "right"), ("Левый выход", "left")):
                key = f"channel:{side}"
                self._sweep_reference_speaker_options[key] = (None, label, side)
                combo.addItem(f"{label} · без конфигурации", key)
            preferred_key = "channel:right"
        selected_key = previous if combo.findData(previous) >= 0 else preferred_key
        selected_index = combo.findData(selected_key) if selected_key is not None else 0
        combo.setCurrentIndex(selected_index if selected_index >= 0 else 0)
        combo.blockSignals(blocked)
        task_running = self._measurement_task is not None and self._measurement_task.is_running
        enabled = self.measurement_mode_combo.currentData() == "sweep" and not task_running
        is_sweep = self.measurement_mode_combo.currentData() == "sweep"
        self.sweep_reference_speaker_label.setVisible(is_sweep)
        combo.setVisible(is_sweep)
        self.new_sweep_session_button.setVisible(is_sweep)
        self.sweep_reference_speaker_label.setEnabled(enabled)
        combo.setEnabled(enabled)
        self.new_sweep_session_button.setEnabled(enabled)
        if enabled:
            self._ensure_sweep_target_differs_from_reference()

    def _refresh(self) -> None:
        self._refresh_measurement_speaker_options()
        project = self._project
        if self.dsp_eq_export_panel is not None:
            self.dsp_eq_export_panel.set_project(project)
        has_project = project is not None
        self.save_button.setEnabled(has_project)
        if not has_project:
            self.project_heading.setText("Проект не открыт")
            self.project_description.setText(
                "Создайте новый проект или откройте существующий файл .awavesq."
            )
            for label in self.summary_labels.values():
                label.setText("—")
            self.project_details.setText("Нет активного проекта.")
            for table in (self.measurements_table, self.profiles_table, self.targets_table):
                if table is not None:
                    table.setRowCount(0)
            self.status.setText("Проект не открыт")
            return

        assert project is not None
        self.project_heading.setText(project.name)
        self.project_description.setText(
            f"Создан: {project.created_at}    Изменён: {project.modified_at}"
        )
        self.summary_labels["measurements"].setText(str(len(project.measurements)))
        self.summary_labels["profiles"].setText(str(len(project.dsp_profiles)))
        self.summary_labels["targets"].setText(str(len(project.target_curves)))
        self.summary_labels["autoeq"].setText(str(len(project.autoeq_results)))
        self.project_details.setText(
            f"ID проекта: {project.project_id}\n"
            f"Версия схемы: {project.schema_version}\n"
            f"Массивов измерений загружено: {len(self._measurement_arrays)}\n"
            f"Путь: {self._project_path or 'ещё не сохранён'}\n"
            f"Состояние: {'есть несохранённые изменения' if self._dirty else 'сохранён'}\n\n"
            "Исходные записи MMM/Sweep и рассчитанные Sweep IR сохраняются в архиве "
            ".awavesq вместе с метаданными измерений."
            + self._system_configuration_summary(project)
        )

        self.measurements_table.setRowCount(len(project.measurements))
        for row, item in enumerate(project.measurements):
            values = (
                item.name,
                item.kind,
                f"{item.sample_rate_hz:,} Hz".replace(",", " "),
                str(item.sample_count),
                str(item.channel_count),
            )
            self._set_table_row(self.measurements_table, row, values)

        if (
            self.profiles_table is not None
            and self.profiles_table is not getattr(self, "dsp_configuration_table", None)
        ):
            self.profiles_table.setRowCount(len(project.dsp_profiles))
            for row, profile in enumerate(project.dsp_profiles):
                values = (
                    profile.name,
                    f"{profile.sample_rate_hz:,} Hz".replace(",", " "),
                    str(len(profile.channels)),
                    str(sum(len(ch.eq_bands) for ch in profile.channels)),
                    str(sum(len(ch.shelf_bands) for ch in profile.channels)),
                    str(sum(len(ch.all_pass_bands) for ch in profile.channels)),
                )
                self._set_table_row(self.profiles_table, row, values)

        if self.targets_table is not None:
            self.targets_table.setRowCount(len(project.target_curves))
            for row, curve in enumerate(project.target_curves):
                values = (
                    curve.name,
                    str(len(curve.frequencies_hz)),
                    f"{curve.frequencies_hz[0]:g}–{curve.frequencies_hz[-1]:g} Hz",
                    f"{min(curve.levels_db):g}–{max(curve.levels_db):g} dB",
                )
                self._set_table_row(self.targets_table, row, values)
        state = " — есть несохранённые изменения" if self._dirty else ""
        self.status.setText(
            f"Открыт проект «{project.name}»"
            + (f" — {self._project_path}" if self._project_path else " — не сохранён")
            + state
        )

    @staticmethod
    def _system_configuration_summary(project: Project) -> str:
        configuration = project.system_configuration
        if configuration is None:
            return "\nКонфигурация акустической системы ещё не задана."
        speakers = sum(item.enabled for item in configuration.speakers)
        curve_name = next(
            (item.name for item in project.target_curves
             if item.target_curve_id == configuration.target_curve_id),
            "не найдена",
        )
        return (
            f"\n\nАкустическая система: {speakers} активных излучателей; "
            f"DSP {configuration.dsp_channel_count} каналов; "
            f"занято {len(configuration.used_dsp_channels)}, "
            f"свободно {configuration.unused_channel_count}. "
            f"Целевая кривая: {curve_name}."
        )

    @staticmethod
    def _set_table_row(table: QTableWidget, row: int, values: tuple[str, ...]) -> None:
        for column, value in enumerate(values):
            table.setItem(row, column, QTableWidgetItem(value))

    def _open_provider_settings(self) -> None:
        if self._provider_settings_factory is None:
            QMessageBox.information(
                self,
                "Настройки AI-провайдеров",
                "Сервис настроек AI-провайдеров не подключён в этой сборке.",
            )
            return
        try:
            from awavesq.ui.ai_provider_settings import CloudProviderSettingsWidget

            service = self._provider_settings_factory()
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Настройки AI-провайдеров",
                f"Окно настроек недоступно: {exc}",
            )
            return
        if self._provider_window is not None:
            self._provider_window.close()
        self._provider_window = CloudProviderSettingsWidget(service)
        self._provider_window.setWindowTitle("AwaveSQ — AI-провайдеры")
        self._provider_window.show()


class VehicleLayout(QWidget):
    """Procedural 3D vehicle scene with perspective projection and selectable speaker anchors.

    Geometry is represented in world coordinates (X=width, Y=length, Z=height).
    The renderer projects shaded mesh faces through a rotatable perspective camera;
    speaker hit targets use the exact same projection as their visible markers.
    """

    _SLOTS = (
        (SpeakerPosition.FRONT_PILLAR, SpeakerSide.LEFT, -0.78, -1.35, 0.88, "A-PILLAR L"),
        (SpeakerPosition.FRONT_PILLAR, SpeakerSide.RIGHT, 0.78, -1.35, 0.88, "A-PILLAR R"),
        (SpeakerPosition.FRONT_DOOR, SpeakerSide.LEFT, -1.02, -0.48, 0.48, "FRONT L"),
        (SpeakerPosition.FRONT_DOOR, SpeakerSide.RIGHT, 1.02, -0.48, 0.48, "FRONT R"),
        (SpeakerPosition.REAR_DOOR, SpeakerSide.LEFT, -1.02, 0.66, 0.48, "REAR L"),
        (SpeakerPosition.REAR_DOOR, SpeakerSide.RIGHT, 1.02, 0.66, 0.48, "REAR R"),
        (SpeakerPosition.TRUNK, SpeakerSide.CENTER, 0.0, 1.55, 0.42, "SUBWOOFER"),
    )

    def __init__(self, selected_callback, parent=None):
        super().__init__(parent)
        self._selected_callback = selected_callback
        self._rows = ()
        self._selected_slot = None
        self._yaw = -48.0
        self._pitch = 14.0
        self._zoom = 1.0
        self._drag_origin = None
        self.setMinimumHeight(470)
        self.setMinimumWidth(420)
        self.setMouseTracking(True)
        self.setToolTip(
            "Перетаскивайте модель для вращения камеры. Колесо мыши — масштаб. "
            "Нажмите на маркер динамика для настройки."
        )

    def set_rows(self, rows):
        self._rows = tuple(rows)
        self.update()

    def zoom_by(self, factor):
        if factor <= 0:
            raise ValueError("Zoom factor must be positive.")
        self._zoom = max(0.68, min(1.65, self._zoom * factor))
        self.update()

    def reset_view(self):
        self._yaw, self._pitch, self._zoom = -48.0, 14.0, 1.0
        self.update()

    def _row_for(self, position, side):
        return next((row for row in self._rows if row.position is position and row.side is side), None)

    def _project(self, point):
        import math
        x, y, z = point
        # Normalize the procedural shell to UNI-S proportions (about
        # 4539 x 1865 x 1680 mm) while retaining the cabin anchor coordinates.
        x *= 0.82
        y *= 1.11
        z *= 1.25
        yaw = math.radians(self._yaw)
        pitch = math.radians(self._pitch)
        # Camera orbit: yaw around vertical axis, then pitch around camera X.
        rx = x * math.cos(yaw) - y * math.sin(yaw)
        ry = x * math.sin(yaw) + y * math.cos(yaw)
        rz = z
        py = ry * math.cos(pitch) - rz * math.sin(pitch)
        depth = 8.8 + ry * math.sin(pitch) + rz * math.cos(pitch)
        focal = min(self.width(), self.height()) * 2.55 * self._zoom
        perspective = focal / max(3.2, depth)
        return (
            self.width() * 0.5 + rx * perspective,
            self.height() * 0.49 + py * perspective,
            depth,
        )

    def _slot_point(self, position, side):
        slot = next(item for item in self._SLOTS if item[0] is position and item[1] is side)
        return self._project((slot[2], slot[3], slot[4]))[:2]

    def _draw_face(self, painter, vertices, color, outline=None):
        from PySide6.QtGui import QPolygonF
        if outline is None:
            outline = QColor("#7890a8")
        from PySide6.QtCore import QPointF
        points = [self._project(vertex) for vertex in vertices]
        painter.setBrush(color)
        painter.setPen(QPen(outline, 1.15))
        painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y, _depth in points]))
        return sum(depth for _x, _y, depth in points) / len(points)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            for position, side, *_ in self._SLOTS:
                x, y = self._slot_point(position, side)
                if (event.position().x() - x) ** 2 + (event.position().y() - y) ** 2 < 23 ** 2:
                    self._selected_slot = (position, side)
                    self._selected_callback(position, side)
                    self.update()
                    return
            self._drag_origin = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_origin is not None and event.buttons() & Qt.MouseButton.LeftButton:
            delta = event.position() - self._drag_origin
            self._yaw = max(-180.0, min(180.0, self._yaw + delta.x() * 0.55))
            self._pitch = max(7.0, min(58.0, self._pitch - delta.y() * 0.35))
            self._drag_origin = event.position()
            self.update()
        else:
            hovered = any(
                (event.position().x() - self._slot_point(p, s)[0]) ** 2
                + (event.position().y() - self._slot_point(p, s)[1]) ** 2 < 23 ** 2
                for p, s, *_ in self._SLOTS
            )
            self.setCursor(Qt.CursorShape.PointingHandCursor if hovered else Qt.CursorShape.OpenHandCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_origin = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        self.zoom_by(1.10 if event.angleDelta().y() > 0 else 1.0 / 1.10)
        event.accept()

    def paintEvent(self, event):
        del event
        import math
        from PySide6.QtCore import QPointF, QRectF
        from PySide6.QtGui import QRadialGradient
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        # Studio floor and soft contact shadow.
        shadow = QRadialGradient(self.width() * .5, self.height() * .52, self.width() * .43)
        shadow.setColorAt(0, QColor(4, 9, 17, 125))
        shadow.setColorAt(1, QColor(4, 9, 17, 0))
        painter.fillRect(self.rect(), shadow)

        # Body is a low-poly closed shell: lower sill, shoulder and roof rings.
        rings = [
            [(-.72,-2.05,.34),(.72,-2.05,.34),(.98,-1.62,.34),(1.04,1.55,.34),(.78,2.02,.34),(-.78,2.02,.34),(-1.04,1.55,.34),(-1.04,-1.62,.34)],
            [(-.92,-1.78,.78),(.92,-1.78,.78),(1.02,-1.35,.86),(1.02,1.32,.82),(.82,1.82,.70),(-.82,1.82,.70),(-1.02,1.32,.82),(-1.02,-1.35,.86)],
        ]
        faces = []
        lower, upper = rings
        for index in range(8):
            nxt = (index + 1) % 8
            faces.append(([lower[index], lower[nxt], upper[nxt], upper[index]], index))
        faces.sort(key=lambda item: sum(self._project(v)[2] for v in item[0]) / 4, reverse=True)
        for vertices, index in faces:
            shade = ("#263b53", "#344d68", "#405c78", "#314b65")[index % 4]
            self._draw_face(painter, vertices, QColor(shade), QColor("#8299b0"))

        # Cabin glazing and roof form separate elevated surfaces.
        cabin = [
            ((-.76,-1.30,.88),(.76,-1.30,.88),(.56,-.68,1.43),(-.56,-.68,1.43),"#21435b"),
            ((-.56,-.68,1.43),(.56,-.68,1.43),(.58,.78,1.40),(-.58,.78,1.40),"#17364c"),
            ((-.58,.78,1.40),(.58,.78,1.40),(.78,1.48,.78),(-.78,1.48,.78),"#25465d"),
            ((-.76,-1.30,.88),(-.56,-.68,1.43),(-.58,.78,1.40),(-.82,1.48,.78),"#31566e"),
            ((.76,-1.30,.88),(.82,1.48,.78),(.58,.78,1.40),(.56,-.68,1.43),"#294b64"),
        ]
        for vertices in cabin:
            self._draw_face(painter, vertices[:4], QColor(vertices[4]), QColor("#9bb3c8"))
        roof = [(-.56,-.68,1.44),(.56,-.68,1.44),(.58,.78,1.41),(-.58,.78,1.41)]
        self._draw_face(painter, roof, QColor("#526c83"), QColor("#b1c2d1"))

        # Wheel cylinders are drawn as perspective ellipses at all four corners.
        for x in (-1.02, 1.02):
            for y in (-1.28, 1.38):
                center = self._project((x, y, .30))
                edge_x = self._project((x + .22, y, .30))
                edge_y = self._project((x, y + .36, .30))
                rx = max(5.0, abs(edge_x[0] - center[0]))
                ry = max(7.0, abs(edge_y[1] - center[1]))
                painter.setPen(QPen(QColor("#8193a6"), 1.5))
                painter.setBrush(QColor("#080e17"))
                painter.drawEllipse(QRectF(center[0]-rx, center[1]-ry, 2*rx, 2*ry))
                painter.setBrush(QColor("#34475c"))
                painter.drawEllipse(QRectF(center[0]-rx*.52, center[1]-ry*.52, rx*1.04, ry*1.04))

        # UNI-S / CS55 Plus signature body details. The front is at negative Y.
        # Hood crown and sharply sloped front edge.
        self._draw_face(painter,
            [(-.82,-1.92,.79),(.82,-1.92,.79),(.72,-1.28,.88),(-.72,-1.28,.88)],
            QColor("#536b83"), QColor("#a6b8c9"))
        self._draw_face(painter,
            [(-.72,-1.92,.79),(.72,-1.92,.79),(.63,-1.78,.84),(-.63,-1.78,.84)],
            QColor("#647b91"), QColor("#aebdca"))

        def trim_line(points, color, width=2.0):
            painter.setPen(QPen(QColor(color), width, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            projected = [self._project(point) for point in points]
            for first, second in zip(projected, projected[1:], strict=False):
                painter.drawLine(QPointF(first[0], first[1]), QPointF(second[0], second[1]))

        # Large geometric grille, central Changan badge and lower intake.
        self._draw_face(painter,
            [(-.70,-2.075,.72),(.70,-2.075,.72),(.60,-2.085,.43),(-.60,-2.085,.43)],
            QColor("#101a25"), QColor("#8295a8"))
        for z in (.47, .53, .59, .65, .70):
            trim_line([(-.64,-2.09,z),(.64,-2.09,z)], "#536779", 1.15)
        for x in (-.52,-.39,-.26,-.13,0,.13,.26,.39,.52):
            trim_line([(x,-2.092,.45),(x*.88,-2.092,.69)], "#344b60", .9)
        badge = self._project((0,-2.105,.64))
        painter.setPen(QPen(QColor("#dce6ef"), 2.2))
        painter.setBrush(QColor("#263b50"))
        painter.drawEllipse(QPointF(badge[0], badge[1]), 8, 8)
        painter.setPen(QPen(QColor("#dce6ef"), 1.4))
        painter.drawLine(QPointF(badge[0]-4,badge[1]), QPointF(badge[0]+4,badge[1]))
        self._draw_face(painter,
            [(-.57,-2.09,.38),(.57,-2.09,.38),(.48,-2.04,.29),(-.48,-2.04,.29)],
            QColor("#0a111a"), QColor("#63788c"))

        # Narrow swept LED headlamps and the characteristic vertical red bumper accents.
        for sign in (-1, 1):
            self._draw_face(painter,
                [(sign*.70,-2.08,.76),(sign*.94,-1.91,.73),
                 (sign*.91,-1.83,.66),(sign*.65,-2.02,.68)],
                QColor("#b8d5e8"), QColor("#e0edf5"))
            trim_line([(sign*.70,-2.09,.72),(sign*.91,-1.93,.70)], "#f0f7ff", 2.1)
            trim_line([(sign*.88,-1.91,.62),(sign*.91,-1.87,.40),
                       (sign*.88,-1.80,.34)], "#d84b4e", 3.2)
            trim_line([(sign*.96,-1.62,.82),(sign*1.04,-1.45,.78)], "#b9c9d8", 2.0)

        # UNI-S side surfacing: rising shoulder crease, lower red accent and door breaks.
        for sign in (-1, 1):
            trim_line([(sign*1.015,-1.30,.78),(sign*1.045,-.55,.79),
                       (sign*1.035,.35,.77),(sign*.98,1.30,.72)], "#91a6b9", 1.8)
            trim_line([(sign*1.025,-1.30,.39),(sign*1.04,-.45,.36),
                       (sign*1.02,.55,.36),(sign*.94,1.50,.38)], "#b94c50", 2.5)
            trim_line([(sign*1.035,-.05,.72),(sign*1.04,-.05,.48)], "#192b3d", 1.0)
            trim_line([(sign*1.035,1.02,.70),(sign*1.02,1.02,.47)], "#192b3d", 1.0)
            # Flush door handles and black mirror housings.
            trim_line([(sign*1.045,-.30,.70),(sign*1.045,-.12,.70)], "#d2dce5", 2.0)
            trim_line([(sign*1.045,.76,.68),(sign*1.045,.94,.68)], "#d2dce5", 2.0)
            self._draw_face(painter,
                [(sign*.98,-1.36,.91),(sign*1.23,-1.40,.91),
                 (sign*1.28,-1.18,.88),(sign*1.00,-1.14,.88)],
                QColor("#172535"), QColor("#8298ad"))
            trim_line([(sign*1.08,-1.37,.91),(sign*1.20,-1.36,.91)], "#b8c9d8", 1.2)

            # Sculpted wheel-arch lips following the wheel circumference.
            for wheel_y in (-1.28, 1.38):
                arch = []
                for step in range(13):
                    angle = math.radians(200 + step * (140 / 12))
                    arch.append((sign*1.055, wheel_y + .48*math.cos(angle),
                                 .31 + .48*math.sin(angle)))
                trim_line(arch, "#111c29", 4.0)
                trim_line([(x*1.001,y,z+.035) for x,y,z in arch], "#62788d", 1.0)

        # Rear roof spoiler and full-width red LED tail signature.
        self._draw_face(painter,
            [(-.82,1.78,.91),(.82,1.78,.91),(.88,1.98,.83),(-.88,1.98,.83)],
            QColor("#111c29"), QColor("#72869a"))
        trim_line([(-.86,2.025,.82),(.86,2.025,.82)], "#df5157", 3.4)
        trim_line([(-.78,2.03,.82),(-.91,1.94,.72)], "#ef6265", 2.1)
        trim_line([(.78,2.03,.82),(.91,1.94,.72)], "#ef6265", 2.1)
        self._draw_face(painter,
            [(-.48,2.035,.48),(.48,2.035,.48),(.42,2.04,.37),(-.42,2.04,.37)],
            QColor("#111b27"), QColor("#536b80"))
        for sign in (-1, 1):
            trim_line([(sign*.73,2.04,.38),(sign*.91,1.96,.34)], "#aebdca", 2.0)

        # Markers are anchored to 3D speaker coordinates and share projection with hit-testing.
        for position, side, _x, _y, _z, label in self._SLOTS:
            x, y = self._slot_point(position, side)
            row = self._row_for(position, side)
            active = bool(row and row.enabled.isChecked())
            selected = self._selected_slot == (position, side)
            channel = ""
            if active and row is not None:
                channels = [str(row.channel1.value())]
                if row.speaker_type.currentData() is SpeakerType.SUBWOOFER and row.channel2_enabled.isChecked():
                    channels.append(str(row.channel2.value()))
                channel = " / ".join(f"ch{item}" for item in channels)
            radius = 13 if selected else 10
            painter.setPen(QPen(QColor("#eaf5ff") if active else QColor("#60758b"), 2))
            painter.setBrush(QColor("#19b6a4") if selected else (QColor("#2588c7") if active else QColor("#26384b")))
            painter.drawEllipse(QPointF(x, y), radius, radius)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(x, y), radius + 4, radius + 4)
            painter.setPen(QColor("#d8e6f3") if active else QColor("#8294a8"))
            painter.drawText(QRectF(x-49, y+14, 98, 15), Qt.AlignmentFlag.AlignHCenter, label)
            if channel:
                painter.setPen(QColor("#6ed9ce"))
                painter.drawText(QRectF(x-44, y+28, 88, 13), Qt.AlignmentFlag.AlignHCenter, channel)

        painter.setPen(QColor("#8fa5bb"))
        painter.drawText(QRectF(10, self.height()-23, self.width()-20, 17),
                         Qt.AlignmentFlag.AlignHCenter,
                         "3D: ВРАЩЕНИЕ МЫШЬЮ  ·  КОЛЕСО: МАСШТАБ  ·  ВЫБЕРИТЕ МАРКЕР ДИНАМИКА")

class SpeakerRow:
    def __init__(self, position, side, label, allowed_types, default_type, channel):
        self.speaker_id = str(uuid4())
        self.position = position
        self.side = side
        self.label = label
        self.enabled = QCheckBox(label)
        self.enabled.setChecked(position is SpeakerPosition.FRONT_PILLAR or position is SpeakerPosition.FRONT_DOOR)
        self.speaker_type = QComboBox()
        self._types = tuple(allowed_types)
        for item in self._types:
            self.speaker_type.addItem({
                SpeakerType.FULLRANGE: "fullrange",
                SpeakerType.TWEETER: "tweeter",
                SpeakerType.MIDBASS: "midbass",
                SpeakerType.COAXIAL: "coaxial",
                SpeakerType.SUBWOOFER: "subwoofer",
            }[item], item)
        self.speaker_type.setCurrentIndex(self._types.index(default_type))
        self.channel1 = QSpinBox()
        self.channel1.setRange(1, 32)
        self.channel1.setValue(channel)
        self.channel2_enabled = QCheckBox("2 канала")
        self.channel2_enabled.setChecked(False)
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
        self.hpf_alignment.currentIndexChanged.connect(
            lambda _index: self._sync_slope_options(self.hpf_alignment, self.hpf_slope)
        )
        self._sync_slope_options(self.hpf_alignment, self.hpf_slope)
        self.lpf_enabled = QCheckBox("LPF")
        self.lpf_enabled.setChecked(False)
        self.lpf = QDoubleSpinBox()
        self.lpf.setRange(10, 30000)
        self.lpf.setDecimals(1)
        self.lpf.setValue(70 if position is SpeakerPosition.TRUNK else 400)
        self.lpf.setSuffix(" Hz")
        self.lpf_alignment = self._alignment_combo()
        self.lpf_slope = self._slope_combo()
        self.lpf_alignment.currentIndexChanged.connect(
            lambda _index: self._sync_slope_options(self.lpf_alignment, self.lpf_slope)
        )
        self._sync_slope_options(self.lpf_alignment, self.lpf_slope)
        self.enabled.toggled.connect(self._sync)
        self.speaker_type.currentIndexChanged.connect(self._sync)
        self.hpf_enabled.toggled.connect(self._sync)
        self.lpf_enabled.toggled.connect(self._sync)
        self.channel2_enabled.toggled.connect(self._sync)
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
        combo.setCurrentIndex(combo.findData(24))
        return combo

    @staticmethod
    def _sync_slope_options(alignment, slope):
        alignment_value = CrossoverAlignment(alignment.currentData())
        allowed = (12, 24, 36, 48) if alignment_value is CrossoverAlignment.LINKWITZ_RILEY else (
            6, 12, 18, 24, 30, 36, 42, 48
        )
        current = slope.currentData()
        selected = current if current in allowed else (24 if 24 in allowed else allowed[0])
        slope.blockSignals(True)
        slope.clear()
        for value in allowed:
            slope.addItem(f"{value} dB/oct", value)
        slope.setCurrentIndex(slope.findData(selected))
        slope.blockSignals(False)

    def _sync(self):
        active = self.enabled.isChecked()
        sub = SpeakerType(self.speaker_type.currentData()) is SpeakerType.SUBWOOFER
        self.speaker_type.setEnabled(active)
        self.channel1.setEnabled(active)
        self.channel2_enabled.setVisible(sub)
        self.channel2_enabled.setEnabled(active and sub)
        self.channel2.setVisible(sub)
        self.channel2.setEnabled(active and sub and self.channel2_enabled.isChecked())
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
        kind = SpeakerType(self.speaker_type.currentData())
        channels = (self.channel1.value(),)
        if kind is SpeakerType.SUBWOOFER and self.channel2_enabled.isChecked():
            channels = (self.channel1.value(), self.channel2.value())

        def crossover(enabled, crossover_kind, frequency, alignment, slope):
            if not enabled.isChecked():
                return None
            return AcousticCrossover(
                crossover_kind, frequency.value(), CrossoverAlignment(alignment.currentData()), slope.currentData()
            )

        return VehicleSpeaker(
            speaker_id=self.speaker_id, name=self.label, position=self.position, side=self.side,
            speaker_type=kind, dsp_channel_ids=channels,
            acoustic_hpf=crossover(self.hpf_enabled, CrossoverKind.HIGH_PASS,
                                   self.hpf, self.hpf_alignment, self.hpf_slope),
            acoustic_lpf=crossover(self.lpf_enabled, CrossoverKind.LOW_PASS,
                                   self.lpf, self.lpf_alignment, self.lpf_slope),
        )


class SpeakerEditorDialog(QDialog):
    """Focused editor opened directly from a speaker anchor on the vehicle."""

    def __init__(self, row, channel_count, occupied_channels, parent=None):
        super().__init__(parent)
        apply_dark_theme(self)
        self.setWindowTitle(f"Настройка динамика · {row.label}")
        self.setMinimumWidth(470)
        self._row = row
        self._occupied = set(occupied_channels)
        self._own_channels = {row.channel1.value()}
        if row.channel2_enabled.isChecked():
            self._own_channels.add(row.channel2.value())

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 20, 22, 18)
        root.setSpacing(13)

        title = QLabel(row.label)
        title.setObjectName("pageTitle")
        subtitle = QLabel("Параметры выбранного излучателя и его маршрутизация в DSP")
        subtitle.setObjectName("muted")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)

        self.enabled = QCheckBox("Использовать этот динамик в конфигурации")
        self.enabled.setChecked(row.enabled.isChecked())
        root.addWidget(self.enabled)

        basics = QFormLayout()
        basics.setHorizontalSpacing(18)
        basics.setVerticalSpacing(9)
        self.speaker_type = QComboBox()
        for item in row._types:
            self.speaker_type.addItem({
                SpeakerType.FULLRANGE: "Fullrange",
                SpeakerType.TWEETER: "Tweeter",
                SpeakerType.MIDBASS: "Midbass",
                SpeakerType.COAXIAL: "Coaxial",
                SpeakerType.SUBWOOFER: "Subwoofer",
            }[item], item)
        self.speaker_type.setCurrentIndex(self.speaker_type.findData(row.speaker_type.currentData()))
        basics.addRow("Тип динамика", self.speaker_type)
        root.addLayout(basics)

        channel_title = QLabel("МАРШРУТИЗАЦИЯ DSP")
        channel_title.setObjectName("sectionTitle")
        root.addWidget(channel_title)
        channel_form = QFormLayout()
        channel_form.setHorizontalSpacing(18)
        channel_form.setVerticalSpacing(9)
        self.channel1 = self._channel_combo(channel_count, row.channel1.value())
        channel_form.addRow("Основной выход", self.channel1)
        self.channel2_enabled = QCheckBox("Назначить второй канал")
        self.channel2_enabled.setChecked(row.channel2_enabled.isChecked())
        self.channel2 = self._channel_combo(channel_count, row.channel2.value())
        channel_form.addRow("", self.channel2_enabled)
        channel_form.addRow("Второй выход", self.channel2)
        root.addLayout(channel_form)

        acoustic_title = QLabel("АКУСТИЧЕСКИЕ ГРАНИЦЫ")
        acoustic_title.setObjectName("sectionTitle")
        root.addWidget(acoustic_title)
        self.hpf_enabled = QCheckBox("Включить акустический HPF")
        self.hpf_enabled.setChecked(row.hpf_enabled.isChecked())
        self.hpf = self._frequency_spin(row.hpf)
        self.hpf_alignment = self._copy_combo(row.hpf_alignment)
        self.hpf_slope = self._copy_combo(row.hpf_slope)
        hpf_form = QFormLayout()
        hpf_form.addRow("", self.hpf_enabled)
        hpf_form.addRow("Частота HPF", self.hpf)
        hpf_form.addRow("Тип характеристики", self.hpf_alignment)
        hpf_form.addRow("Крутизна", self.hpf_slope)
        root.addLayout(hpf_form)

        self.lpf_enabled = QCheckBox("Включить акустический LPF")
        self.lpf_enabled.setChecked(row.lpf_enabled.isChecked())
        self.lpf = self._frequency_spin(row.lpf)
        self.lpf_alignment = self._copy_combo(row.lpf_alignment)
        self.lpf_slope = self._copy_combo(row.lpf_slope)
        lpf_form = QFormLayout()
        lpf_form.addRow("", self.lpf_enabled)
        lpf_form.addRow("Частота LPF", self.lpf)
        lpf_form.addRow("Тип характеристики", self.lpf_alignment)
        lpf_form.addRow("Крутизна", self.lpf_slope)
        root.addLayout(lpf_form)

        note = QLabel("Здесь задаются акустические характеристики установленного динамика. "
                      "Цифровые фильтры DSP настраиваются отдельно.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        root.addWidget(note)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel |
                                   QDialogButtonBox.StandardButton.Save)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.enabled.toggled.connect(self._sync)
        self.speaker_type.currentIndexChanged.connect(self._sync)
        self.channel2_enabled.toggled.connect(self._sync)
        self.hpf_enabled.toggled.connect(self._sync)
        self.lpf_enabled.toggled.connect(self._sync)
        self._sync()

    def _channel_combo(self, maximum, selected):
        combo = QComboBox()
        for channel in range(1, maximum + 1):
            occupied = channel in self._occupied and channel not in self._own_channels
            combo.addItem(f"ch{channel}" + (" · занято" if occupied else ""), channel)
            if occupied:
                item = combo.model().item(combo.count() - 1)
                if item is not None:
                    item.setEnabled(False)
        index = combo.findData(selected)
        combo.setCurrentIndex(index if index >= 0 else 0)
        return combo

    @staticmethod
    def _copy_combo(source):
        combo = QComboBox()
        for index in range(source.count()):
            combo.addItem(source.itemText(index), source.itemData(index))
        combo.setCurrentIndex(source.currentIndex())
        return combo

    @staticmethod
    def _frequency_spin(source):
        spin = QDoubleSpinBox()
        spin.setRange(source.minimum(), source.maximum())
        spin.setDecimals(source.decimals())
        spin.setSingleStep(source.singleStep())
        spin.setSuffix(source.suffix())
        spin.setValue(source.value())
        return spin

    def _sync(self, *_args):
        active = self.enabled.isChecked()
        subwoofer = self.speaker_type.currentData() is SpeakerType.SUBWOOFER
        self.speaker_type.setEnabled(active)
        self.channel1.setEnabled(active)
        self.channel2_enabled.setVisible(subwoofer)
        self.channel2_enabled.setEnabled(active and subwoofer)
        self.channel2.setVisible(subwoofer)
        self.channel2.setEnabled(active and subwoofer and self.channel2_enabled.isChecked())
        for enabled, controls in (
            (self.hpf_enabled, (self.hpf, self.hpf_alignment, self.hpf_slope)),
            (self.lpf_enabled, (self.lpf, self.lpf_alignment, self.lpf_slope)),
        ):
            enabled.setEnabled(active)
            for control in controls:
                control.setEnabled(active and enabled.isChecked())

    def _accept(self):
        channels = [self.channel1.currentData()]
        if self.speaker_type.currentData() is SpeakerType.SUBWOOFER and self.channel2_enabled.isChecked():
            channels.append(self.channel2.currentData())
        if len(channels) != len(set(channels)):
            QMessageBox.warning(self, "Назначение каналов", "Основной и второй выходы должны отличаться.")
            return
        self.accept()

    def apply_to_row(self):
        row = self._row
        row.enabled.setChecked(self.enabled.isChecked())
        row.speaker_type.setCurrentIndex(row.speaker_type.findData(self.speaker_type.currentData()))
        row.channel1.setValue(int(self.channel1.currentData()))
        row.channel2_enabled.setChecked(self.channel2_enabled.isChecked())
        row.channel2.setValue(int(self.channel2.currentData()))
        for source_enabled, source_spin, source_alignment, source_slope, target_enabled, target_spin, target_alignment, target_slope in (
            (self.hpf_enabled, self.hpf, self.hpf_alignment, self.hpf_slope,
             row.hpf_enabled, row.hpf, row.hpf_alignment, row.hpf_slope),
            (self.lpf_enabled, self.lpf, self.lpf_alignment, self.lpf_slope,
             row.lpf_enabled, row.lpf, row.lpf_alignment, row.lpf_slope),
        ):
            target_enabled.setChecked(source_enabled.isChecked())
            target_spin.setValue(source_spin.value())
            target_alignment.setCurrentIndex(target_alignment.findData(source_alignment.currentData()))
            target_slope.setCurrentIndex(target_slope.findData(source_slope.currentData()))
        row._sync()


class SystemConfigurationDialog(QDialog):
    """Collect DSP channel count, speaker map, acoustic crossovers and target."""

    def __init__(
        self, parent=None, *, initial_configuration: SystemConfiguration | None = None,
        initial_target_curve: ProjectTargetCurve | None = None,
    ):
        super().__init__(parent)
        apply_dark_theme(self)
        self.setWindowTitle("Конфигурация автомобильной аудиосистемы")
        self.resize(1360, 900)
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
        vehicle_header = QHBoxLayout()
        vehicle_header.addWidget(QLabel("ИНТЕРАКТИВНАЯ МОДЕЛЬ"))
        vehicle_header.addStretch(1)
        zoom_out = QPushButton("−")
        zoom_out.setToolTip("Уменьшить масштаб")
        zoom_out.clicked.connect(lambda: self.vehicle.zoom_by(1.0 / 1.15))
        zoom_in = QPushButton("+")
        zoom_in.setToolTip("Увеличить масштаб")
        zoom_in.clicked.connect(lambda: self.vehicle.zoom_by(1.15))
        reset_view = QPushButton("Сбросить вид")
        reset_view.clicked.connect(self.vehicle.reset_view)
        vehicle_header.addWidget(zoom_out)
        vehicle_header.addWidget(zoom_in)
        vehicle_header.addWidget(reset_view)
        root.addLayout(vehicle_header)
        root.addWidget(self.vehicle)
        root.addWidget(QLabel(
            "Отметьте используемые динамики, назначьте выходы DSP. "
            "HPF и LPF ниже описывают акустические границы, а не цифровые фильтры."
        ))
        self.rows = []
        table = QTableWidget(0, 13)
        table.setHorizontalHeaderLabels([
            "Speaker / enabled", "Type", "ch1", "2 channels", "ch2", "HPF", "Frequency",
            "HPF type", "HPF slope", "LPF", "LPF frequency", "LPF type", "LPF slope",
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
            (SpeakerPosition.TRUNK, SpeakerSide.CENTER, "subwoofer",
             (SpeakerType.SUBWOOFER,), SpeakerType.SUBWOOFER, 7),
        ]
        for definition in definitions:
            row = SpeakerRow(*definition)
            self.rows.append(row)
            index = table.rowCount()
            table.insertRow(index)
            widgets = [
                row.enabled, row.speaker_type, row.channel1, row.channel2_enabled, row.channel2,
                row.hpf_enabled, row.hpf, row.hpf_alignment, row.hpf_slope,
                row.lpf_enabled, row.lpf, row.lpf_alignment, row.lpf_slope,
            ]
            for column, widget in enumerate(widgets):
                table.setCellWidget(index, column, widget)
        self.vehicle.set_rows(self.rows)
        table.setMinimumHeight(300)
        table.resizeColumnsToContents()
        # The vehicle is the primary selector. Detailed values are edited in
        # one focused menu opened by clicking the corresponding speaker.
        table.hide()
        self.speaker_selection_hint = QLabel(
            "Нажмите на динамик в модели автомобиля, чтобы открыть его меню. "
            "Назначение ch1, ch2 и акустические параметры находятся в одном окне."
        )
        self.speaker_selection_hint.setObjectName("muted")
        self.speaker_selection_hint.setWordWrap(True)
        root.addWidget(self.speaker_selection_hint)
        curve_form = QFormLayout()
        self.target_curve_path = QLineEdit()
        self.target_curve_path.setReadOnly(True)
        self.target_curve_path.setPlaceholderText("TXT-файл целевой кривой не выбран")
        self.target_curve_status = QLabel("Загрузите готовую целевую кривую в формате TXT.")
        self.target_curve_status.setWordWrap(True)
        browse_curve = QPushButton("Загрузить TXT…")
        browse_curve.clicked.connect(self._browse_target_curve)
        curve_file_row = QHBoxLayout()
        curve_file_row.addWidget(self.target_curve_path, 1)
        curve_file_row.addWidget(browse_curve)
        curve_form.addRow("Файл целевой кривой:", curve_file_row)
        curve_form.addRow("Проверка файла:", self.target_curve_status)
        root.addLayout(curve_form)
        note = QLabel(
            "Формат: два столбца — частота в Гц и уровень в дБ. "
            "Поддерживаются пробелы, табуляция, запятая, точка с запятой или двоеточие; "
            "строки комментариев начинаются с # или //. Частоты должны идти строго по возрастанию."
        )
        note.setWordWrap(True)
        root.addWidget(note)
        self._loaded_target_curve = None
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel |
                                   QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self._table = table
        self.channel_count.valueChanged.connect(self._sync_channel_ranges)
        self._sync_channel_ranges(self.channel_count.value())
        self._load_initial_configuration(initial_configuration, initial_target_curve)

    def _load_initial_configuration(self, configuration, target_curve):
        if configuration is not None:
            self.channel_count.setValue(configuration.dsp_channel_count)
            configured = {(item.position, item.side): item for item in configuration.speakers}
            for row in self.rows:
                speaker = configured.get((row.position, row.side))
                row.enabled.setChecked(speaker is not None and speaker.enabled)
                if speaker is None:
                    continue
                row.speaker_id = speaker.speaker_id
                row.speaker_type.setCurrentIndex(row.speaker_type.findData(speaker.speaker_type))
                row.channel1.setValue(speaker.dsp_channel_ids[0])
                if len(speaker.dsp_channel_ids) == 2:
                    row.channel2_enabled.setChecked(True)
                    row.channel2.setValue(speaker.dsp_channel_ids[1])
                for enabled, control, alignment, slope, crossover in (
                    (row.hpf_enabled, row.hpf, row.hpf_alignment, row.hpf_slope, speaker.acoustic_hpf),
                    (row.lpf_enabled, row.lpf, row.lpf_alignment, row.lpf_slope, speaker.acoustic_lpf),
                ):
                    enabled.setChecked(crossover is not None)
                    if crossover is not None:
                        control.setValue(crossover.frequency_hz)
                        alignment.setCurrentIndex(alignment.findData(crossover.alignment))
                        slope.setCurrentIndex(slope.findData(crossover.slope_db_oct))
        if target_curve is not None:
            self._loaded_target_curve = target_curve
            self.target_curve_path.setText(f"Сохранённая кривая: {target_curve.name}")
            self.target_curve_status.setText(
                f"Загружена из проекта: {len(target_curve.frequencies_hz)} точек, "
                f"{target_curve.frequencies_hz[0]:g}–{target_curve.frequencies_hz[-1]:g} Гц."
            )

    def _sync_channel_ranges(self, maximum):
        for row in self.rows:
            row.channel1.setMaximum(maximum)
            row.channel2.setMaximum(maximum)

    def _select_position(self, position, side):
        row = next(
            (item for item in self.rows if item.position is position and item.side is side),
            None,
        )
        if row is None:
            return
        # Keep the hidden configuration table's selection synchronized with
        # the 3D vehicle hit target; this is also the stable speaker-row identity.
        self._table.setCurrentCell(self.rows.index(row), 0)
        occupied = {
            channel
            for other in self.rows
            if other is not row and other.enabled.isChecked()
            for channel in (
                (other.channel1.value(), other.channel2.value())
                if other.speaker_type.currentData() is SpeakerType.SUBWOOFER
                   and other.channel2_enabled.isChecked()
                else (other.channel1.value(),)
            )
        }
        editor = SpeakerEditorDialog(
            row, self.channel_count.value(), occupied, parent=self
        )
        # QDialog.open() keeps the editor modal without blocking the Qt event loop.
        # This is essential for responsive speaker selection and automated UI tests.
        def apply_editor_changes():
            editor.apply_to_row()
            self.vehicle.set_rows(self.rows)
            self._update_speaker_selection_hint()

        editor.accepted.connect(apply_editor_changes)
        editor.open()

    def _update_speaker_selection_hint(self):
        active = [row for row in self.rows if row.enabled.isChecked()]
        assigned = sum(
            2 if row.speaker_type.currentData() is SpeakerType.SUBWOOFER
               and row.channel2_enabled.isChecked() else 1
            for row in active
        )
        self.speaker_selection_hint.setText(
            f"Настроено динамиков: {len(active)} из {len(self.rows)} · "
            f"Назначено выходов DSP: {assigned}. "
            "Нажмите на другой динамик, чтобы открыть его параметры."
        )

    def _browse_target_curve(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Загрузить целевую кривую", "", "Текстовые файлы (*.txt);;Все файлы (*)"
        )
        if not filename:
            return
        try:
            content = Path(filename).read_text(encoding="utf-8-sig")
            frequencies, levels = parse_target_curve_txt(content)
            curve = ProjectTargetCurve(
                target_curve_id=str(uuid4()),
                name=Path(filename).stem,
                frequencies_hz=frequencies,
                levels_db=levels,
            )
        except (OSError, UnicodeError, ValueError, TypeError) as error:
            self._loaded_target_curve = None
            self.target_curve_path.clear()
            self.target_curve_status.setText(f"Файл отклонён: {error}")
            QMessageBox.warning(self, "Ошибка целевой кривой", str(error))
            return
        self._loaded_target_curve = curve
        self.target_curve_path.setText(filename)
        self.target_curve_status.setText(
            f"Проверка пройдена: {len(frequencies)} точек, "
            f"{frequencies[0]:g}–{frequencies[-1]:g} Гц, "
            f"{min(levels):g}…{max(levels):g} дБ."
        )

    def _accept(self):
        try:
            if self._loaded_target_curve is None:
                raise ValueError("Сначала загрузите готовую целевую кривую в формате TXT.")
            curve = self._loaded_target_curve
            speakers = tuple(item for row in self.rows if (item := row.build()) is not None)
            channel_assignments = [
                channel for speaker in speakers for channel in speaker.dsp_channel_ids
            ]
            if len(channel_assignments) != len(set(channel_assignments)):
                raise ValueError("Один выход DSP нельзя назначить нескольким динамикам.")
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
