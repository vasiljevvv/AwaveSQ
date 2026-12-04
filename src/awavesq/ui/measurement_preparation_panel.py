"""Dedicated, mode-specific preparation pages for MMM and Sweep."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QLabel,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from awavesq.application.use_cases.measurement_preparation import (
    MeasurementMode,
    MeasurementPreparation,
)


class MeasurementPreparationPanel(QFrame):
    """Show separate MMM and Sweep pages with independent physical confirmations."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("measurementPreparationPanel")
        self.setProperty("panel", True)
        self._preparation = MeasurementPreparation.start(MeasurementMode.MMM)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)

        self.pages = QStackedWidget()
        self.pages.setObjectName("measurementPreparationPages")
        self._mmm_page, self._mmm_heading, self._mmm_instruction, self._mmm_confirmation = self._build_page(
            "Подготовка MMM · пространственное измерение",
            "Перемещение микрофона обязательно: во время непрерывной записи медленно "
            "перемещайте его рукой вокруг головы и обоих ушей. Неподвижная точка не подходит для MMM.",
            "Я готов перемещать микрофон в зоне головы слушателя на протяжении MMM",
        )
        self._sweep_page, self._sweep_heading, self._sweep_instruction, self._sweep_confirmation = self._build_page(
            "Подготовка Sweep · измерение в фиксированной точке",
            "Закрепите микрофон на штативе в точке прослушивания. Во время всей "
            "Sweep-серии не касайтесь штатива и не перемещайте микрофон. Если положение "
            "микрофона изменилось, остановите серию и повторите измерение.",
            "Микрофон жёстко закреплён в точке прослушивания; во время всей серии он не будет двигаться",
        )
        self.pages.addWidget(self._mmm_page)
        self.pages.addWidget(self._sweep_page)
        layout.addWidget(self.pages)

        self.routing_confirmation = QCheckBox(
            "Я слышу тестовый сигнал из всех проверенных групп динамиков"
        )
        self.routing_confirmation.setObjectName("measurementRoutingConfirmation")
        self.routing_confirmation.setEnabled(False)
        layout.addWidget(self.routing_confirmation)

        self._acoustic_preflight_passed = False
        self._acoustic_preflight_summary = "Акустический тест ещё не выполнен."
        self.readiness = QLabel()
        self.readiness.setWordWrap(True)
        self.readiness.setMaximumHeight(36)
        self.readiness.setObjectName("muted")
        layout.addWidget(self.readiness)
        self._mmm_confirmation.toggled.connect(
            lambda checked: self._on_confirmation_changed(MeasurementMode.MMM, checked)
        )
        self._sweep_confirmation.toggled.connect(
            lambda checked: self._on_confirmation_changed(MeasurementMode.SWEEP, checked)
        )
        self.routing_confirmation.toggled.connect(self._on_routing_confirmation_changed)
        self._render_readiness()

    def _build_page(
        self, title: str, instruction: str, confirmation: str
    ) -> tuple[QWidget, QLabel, QLabel, QCheckBox]:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        heading = QLabel(title)
        heading.setStyleSheet("font-size: 10pt; font-weight: 650;")
        description = QLabel(instruction)
        description.setWordWrap(True)
        description.setMaximumHeight(34)
        description.setObjectName("muted")
        checkbox = QCheckBox(confirmation)
        checkbox.setObjectName("measurementPhysicalConfirmation")
        layout.addWidget(heading)
        layout.addWidget(description)
        layout.addWidget(checkbox)
        return page, heading, description, checkbox

    @property
    def mode(self) -> MeasurementMode:
        return self._preparation.checks.mode

    @property
    def preparation(self) -> MeasurementPreparation:
        return self._preparation

    @property
    def heading(self) -> QLabel:
        return self._mmm_heading if self.mode is MeasurementMode.MMM else self._sweep_heading

    @property
    def instruction(self) -> QLabel:
        return self._mmm_instruction if self.mode is MeasurementMode.MMM else self._sweep_instruction

    @property
    def physical_confirmation(self) -> QCheckBox:
        return self._mmm_confirmation if self.mode is MeasurementMode.MMM else self._sweep_confirmation

    def set_mode(self, mode: str | MeasurementMode) -> None:
        selected = mode if isinstance(mode, MeasurementMode) else MeasurementMode(mode)
        self._preparation = self._preparation.switch_mode(selected)
        self.invalidate_acoustic_preflight()
        for checkbox in (self._mmm_confirmation, self._sweep_confirmation):
            checkbox.blockSignals(True)
            checkbox.setChecked(False)
            checkbox.blockSignals(False)
        self.pages.setCurrentIndex(0 if selected is MeasurementMode.MMM else 1)
        self._render_readiness()

    def set_environment(
        self,
        *,
        usb_microphone_selected: bool,
        calibration_verified: bool,
        output_routing_verified: bool | None = None,
        ambient_noise_preflight_passed: bool | None = None,
    ) -> None:
        """Refresh only objectively established common prerequisites."""
        for field, value in (
            ("usb_microphone_selected", usb_microphone_selected),
            ("calibration_verified", calibration_verified),
        ):
            self._preparation = self._preparation.confirm(field, value)
        expected_routing = (
            self._acoustic_preflight_passed and self.routing_confirmation.isChecked()
        )
        if output_routing_verified is not None and output_routing_verified is not expected_routing:
            raise ValueError("Output routing can only be verified by a passing acoustic probe and operator confirmation.")
        if (
            ambient_noise_preflight_passed is not None
            and ambient_noise_preflight_passed is not self._acoustic_preflight_passed
        ):
            raise ValueError("Ambient-noise readiness can only be set by the acoustic preflight result.")
        self._render_readiness()

    def set_format_compatibility(self, passed: bool) -> None:
        if not isinstance(passed, bool):
            raise TypeError("passed must be bool.")
        self._preparation = self._preparation.confirm(
            "format_compatibility_verified", passed
        )
        self._render_readiness()

    def invalidate_format_compatibility(self) -> None:
        self._preparation = self._preparation.confirm(
            "format_compatibility_verified", False
        )
        self._render_readiness()

    @property
    def acoustic_preflight_passed(self) -> bool:
        return self._acoustic_preflight_passed

    def set_acoustic_preflight(self, passed: bool, summary: str) -> None:
        if not isinstance(passed, bool):
            raise TypeError("passed must be bool.")
        self._acoustic_preflight_passed = passed
        self._acoustic_preflight_summary = str(summary).strip()
        self.routing_confirmation.setEnabled(passed)
        if not passed:
            self.routing_confirmation.blockSignals(True)
            self.routing_confirmation.setChecked(False)
            self.routing_confirmation.blockSignals(False)
        self._preparation = self._preparation.confirm(
            "ambient_noise_preflight_passed", passed
        )
        self._preparation = self._preparation.confirm(
            "output_routing_verified",
            passed and self.routing_confirmation.isChecked(),
        )
        self._render_readiness()

    def invalidate_acoustic_preflight(self) -> None:
        self._acoustic_preflight_passed = False
        self._acoustic_preflight_summary = "Акустический тест не выполнен или устарел."
        self.routing_confirmation.blockSignals(True)
        self.routing_confirmation.setChecked(False)
        self.routing_confirmation.setEnabled(False)
        self.routing_confirmation.blockSignals(False)
        self._preparation = self._preparation.confirm(
            "ambient_noise_preflight_passed", False
        )
        self._preparation = self._preparation.confirm("output_routing_verified", False)
        self._render_readiness()

    def _on_routing_confirmation_changed(self, checked: bool) -> None:
        if not self._acoustic_preflight_passed:
            return
        self._preparation = self._preparation.confirm("output_routing_verified", checked)
        self._render_readiness()

    def _on_confirmation_changed(self, mode: MeasurementMode, checked: bool) -> None:
        if mode is not self.mode:
            return
        field = (
            "mmm_movement_procedure_confirmed"
            if mode is MeasurementMode.MMM
            else "sweep_microphone_fixed_confirmed"
        )
        self._preparation = self._preparation.confirm(field, checked)
        self._render_readiness()

    def _render_readiness(self) -> None:
        checks = self._preparation.checks
        missing = checks.missing_requirements
        physical_requirement = (
            "Подтверждено перемещение микрофона в зоне головы слушателя"
            if self.mode is MeasurementMode.MMM
            else "Микрофон жёстко закреплён в точке прослушивания и не будет перемещаться"
        )
        physical_ok = physical_requirement not in missing
        physical_state = (
            "Физическая подготовка подтверждена оператором."
            if physical_ok
            else "Физическая подготовка не подтверждена."
        )
        common_missing = [item for item in missing if item != physical_requirement]
        common_state = (
            "Общие проверки ещё не пройдены: " + "; ".join(common_missing)
            if common_missing
            else "Общие проверки подтверждены."
        )
        full_status = (
            physical_state + " " + common_state
            + " " + self._acoustic_preflight_summary
            + " Измерение не запускается: подключение полного конвейера ещё выполняется."
        )
        self.readiness.setToolTip(full_status)
        acoustic_state = "пройден" if self._acoustic_preflight_passed else "не пройден"
        physical_short = "подтверждена" if physical_ok else "не подтверждена"
        self.readiness.setText(
            f"Физическая подготовка: {physical_short} · "
            f"общих замечаний: {len(common_missing)} · "
            f"акустический тест: {acoustic_state} · запуск полного конвейера пока не подключён"
        )
