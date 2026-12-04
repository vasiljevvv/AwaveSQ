"""Mode-specific physical preparation UI for MMM and Sweep."""

from __future__ import annotations

from PySide6.QtWidgets import QCheckBox, QFrame, QLabel, QVBoxLayout, QWidget

from awavesq.application.use_cases.measurement_preparation import (
    MeasurementMode,
    MeasurementPreparation,
)


class MeasurementPreparationPanel(QFrame):
    """Present distinct operator instructions and an explicit physical confirmation."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("measurementPreparationPanel")
        self.setProperty("panel", True)
        self._preparation = MeasurementPreparation.start(MeasurementMode.MMM)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(7)

        self.heading = QLabel()
        self.heading.setStyleSheet("font-size: 11pt; font-weight: 650;")
        self.instruction = QLabel()
        self.instruction.setWordWrap(True)
        self.instruction.setObjectName("muted")
        self.physical_confirmation = QCheckBox()
        self.physical_confirmation.setObjectName("measurementPhysicalConfirmation")
        self.readiness = QLabel()
        self.readiness.setWordWrap(True)
        self.readiness.setObjectName("muted")
        layout.addWidget(self.heading)
        layout.addWidget(self.instruction)
        layout.addWidget(self.physical_confirmation)
        layout.addWidget(self.readiness)
        self.physical_confirmation.toggled.connect(self._on_confirmation_changed)
        self._render()

    @property
    def mode(self) -> MeasurementMode:
        return self._preparation.checks.mode

    @property
    def preparation(self) -> MeasurementPreparation:
        return self._preparation

    def set_mode(self, mode: str | MeasurementMode) -> None:
        selected = mode if isinstance(mode, MeasurementMode) else MeasurementMode(mode)
        self._preparation = self._preparation.switch_mode(selected)
        self.physical_confirmation.blockSignals(True)
        self.physical_confirmation.setChecked(False)
        self.physical_confirmation.blockSignals(False)
        self._render()

    def set_environment(
        self,
        *,
        usb_microphone_selected: bool,
        calibration_verified: bool,
        output_routing_verified: bool = False,
        ambient_noise_preflight_passed: bool = False,
    ) -> None:
        """Refresh only objectively established common prerequisites."""
        for field, value in (
            ("usb_microphone_selected", usb_microphone_selected),
            ("calibration_verified", calibration_verified),
            ("output_routing_verified", output_routing_verified),
            ("ambient_noise_preflight_passed", ambient_noise_preflight_passed),
        ):
            self._preparation = self._preparation.confirm(field, value)
        self._render()

    def _on_confirmation_changed(self, checked: bool) -> None:
        field = (
            "mmm_movement_procedure_confirmed"
            if self.mode is MeasurementMode.MMM
            else "sweep_microphone_fixed_confirmed"
        )
        self._preparation = self._preparation.confirm(field, checked)
        self._render()

    def _render(self) -> None:
        if self.mode is MeasurementMode.MMM:
            self.heading.setText("Подготовка MMM · пространственное измерение")
            self.instruction.setText(
                "Установите себя в обычное место прослушивания. Во время записи "
                "медленно перемещайте микрофон рукой по области вокруг головы и обоих "
                "ушей, выполняя плавные проходы. Перемещение микрофона здесь обязательно: "
                "оно формирует пространственную выборку. Не держите микрофон неподвижно "
                "в одной точке."
            )
            self.physical_confirmation.setText(
                "Я готов перемещать микрофон в зоне головы слушателя на протяжении MMM"
            )
            physical_ok = self._preparation.checks.mmm_movement_procedure_confirmed
        else:
            self.heading.setText("Подготовка Sweep · измерение в фиксированной точке")
            self.instruction.setText(
                "Закрепите микрофон на устойчивом штативе в выбранной точке прослушивания "
                "на высоте и в ориентации, соответствующих измерению. После начала Sweep "
                "не касайтесь штатива и не перемещайте микрофон. Любое смещение делает "
                "результат этой серии недействительным: остановите её и повторите после "
                "повторной фиксации."
            )
            self.physical_confirmation.setText(
                "Микрофон жёстко закреплён в точке прослушивания; во время всей серии он не будет двигаться"
            )
            physical_ok = self._preparation.checks.sweep_microphone_fixed_confirmed

        checks = self._preparation.checks
        missing = checks.missing_requirements
        if not physical_ok:
            physical_state = "Физическая подготовка не подтверждена."
        else:
            physical_state = "Физическая подготовка подтверждена оператором."
        common_missing = [item for item in missing if item != (
            "Подтверждено перемещение микрофона в зоне головы слушателя"
            if self.mode is MeasurementMode.MMM
            else "Микрофон жёстко закреплён в точке прослушивания и не будет перемещаться"
        )]
        common_state = (
            "Общие проверки ещё не пройдены: " + "; ".join(common_missing)
            if common_missing
            else "Общие проверки подтверждены."
        )
        self.readiness.setText(
            physical_state + " " + common_state
            + " Измерение не запускается: подключение полного конвейера ещё выполняется."
        )
