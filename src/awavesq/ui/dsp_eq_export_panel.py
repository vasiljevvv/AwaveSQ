"""Qt panel for explicitly routing persisted AutoEQ PEQ to one DSP channel."""
from __future__ import annotations

import json

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from awavesq.application.use_cases.dsp_eq_copy_paste import BuildDspEqCopyPasteExport
from awavesq.domain.project import Project
from awavesq.infrastructure.dsp_eq_copy_paste import (
    format_dsp_eq_copy_paste,
    format_dsp_eq_headroom_advisory,
    format_dsp_manual_setup_checklist,
)


class DspEqExportPanel(QWidget):
    """Copy one stored AutoEQ result to one explicitly selected DSP channel."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._project: Project | None = None
        self._results: dict[str, object] = {}
        self._speakers: dict[str, object] = {}
        self._source_speaker_id: str | None = None

        layout = QVBoxLayout(self)
        heading = QLabel("PEQ Copy-Paste экспорт")
        heading.setObjectName("pageTitle")
        layout.addWidget(heading)
        description = QLabel(
            "Экспортируются только параметры PEQ. Кроссоверы, уровень канала, "
            "полярность/фаза и задержка настраиваются отдельно вручную."
        )
        description.setWordWrap(True)
        layout.addWidget(description)

        form = QFormLayout()
        self.result_combo = QComboBox()
        self.speaker_combo = QComboBox()
        self.channel_combo = QComboBox()
        form.addRow("Результат AutoEQ:", self.result_combo)
        form.addRow("Динамик:", self.speaker_combo)
        form.addRow("DSP-канал:", self.channel_combo)
        layout.addLayout(form)

        self.source_label = QLabel("Источник измерения: —")
        self.source_label.setWordWrap(True)
        layout.addWidget(self.source_label)
        self.confirm_mapping_checkbox = QCheckBox(
            "Подтверждаю, что выбранный динамик соответствует исходному измерению"
        )
        layout.addWidget(self.confirm_mapping_checkbox)
        self.status_label = QLabel("Откройте проект с сохранённым результатом AutoEQ.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.copy_button = QPushButton("Скопировать PEQ для выбранного канала")
        self.copy_button.setEnabled(False)
        layout.addWidget(self.copy_button)
        self.headroom_label = QLabel("Рекомендация по preamp: —")
        self.headroom_label.setWordWrap(True)
        layout.addWidget(self.headroom_label)
        self.manual_label = QLabel("")
        self.manual_label.setWordWrap(True)
        layout.addWidget(self.manual_label)
        layout.addStretch(1)

        self.result_combo.currentIndexChanged.connect(self._selection_changed)
        self.speaker_combo.currentIndexChanged.connect(self._selection_changed)
        self.channel_combo.currentIndexChanged.connect(self._update_state)
        self.confirm_mapping_checkbox.toggled.connect(self._update_state)
        self.copy_button.clicked.connect(self._copy_selected)

    def set_project(self, project: Project | None) -> None:
        # Keep the user's working selection across ordinary project refreshes.
        previous_result_id = self.result_combo.currentData()
        previous_speaker_id = self.speaker_combo.currentData()
        previous_channel_id = self.channel_combo.currentData()
        previous_manual_confirmation = self.confirm_mapping_checkbox.isChecked()
        previous_source_speaker_id = self._source_speaker_id

        self._project = project
        self._results.clear()
        self._speakers.clear()
        self.result_combo.blockSignals(True)
        self.speaker_combo.blockSignals(True)
        self.channel_combo.blockSignals(True)
        self.result_combo.clear()
        self.speaker_combo.clear()
        self.channel_combo.clear()
        if project is not None:
            for result in project.autoeq_results:
                self._results[result.result_id] = result
                self.result_combo.addItem(
                    f"{result.name} · {len(result.filters)} PEQ · {result.final_rms_error_db:.2f} dB",
                    result.result_id,
                )
            configuration = project.system_configuration
            if configuration is not None:
                for speaker in configuration.speakers:
                    if speaker.enabled:
                        self._speakers[speaker.speaker_id] = speaker
                        self.speaker_combo.addItem(speaker.name, speaker.speaker_id)

        result_index = self.result_combo.findData(previous_result_id)
        speaker_index = self.speaker_combo.findData(previous_speaker_id)
        # If a previously selected identity disappeared, keep the selection
        # empty instead of silently falling back to the first available item.
        if previous_result_id is not None:
            self.result_combo.setCurrentIndex(result_index)
        if previous_speaker_id is not None:
            self.speaker_combo.setCurrentIndex(speaker_index)
        self.result_combo.blockSignals(False)
        self.speaker_combo.blockSignals(False)
        self.channel_combo.blockSignals(False)
        self.confirm_mapping_checkbox.setChecked(False)
        self._selection_changed()

        channel_index = self.channel_combo.findData(previous_channel_id)
        if previous_channel_id is not None:
            self.channel_combo.setCurrentIndex(channel_index)

        # A manual mapping confirmation is retained only for the same result and
        # speaker when the source still has no machine-readable speaker identity.
        same_mapping = (
            previous_manual_confirmation
            and self.result_combo.currentData() == previous_result_id
            and self.speaker_combo.currentData() == previous_speaker_id
            and previous_source_speaker_id is None
            and self._source_speaker_id is None
        )
        if same_mapping:
            self.confirm_mapping_checkbox.setChecked(True)
        self._update_state()

    def _selected_result(self):
        return self._results.get(self.result_combo.currentData())

    def _selected_speaker(self):
        return self._speakers.get(self.speaker_combo.currentData())

    def _selection_changed(self, *_args) -> None:
        self._source_speaker_id = None
        self.channel_combo.blockSignals(True)
        self.channel_combo.clear()
        result = self._selected_result()
        speaker = self._selected_speaker()
        source_text = "Источник измерения: —"
        if result is not None and self._project is not None:
            source = next(
                (item for item in self._project.measurements
                 if item.measurement_id == result.source_measurement_id),
                None,
            )
            if source is not None:
                source_text = f"Источник измерения: {source.name} ({source.kind})"
                if source.analysis_metadata_json:
                    try:
                        metadata = json.loads(source.analysis_metadata_json)
                    except (TypeError, ValueError):
                        metadata = {}
                    for key in ("speaker_id", "measured_speaker_id"):
                        value = metadata.get(key)
                        if isinstance(value, str) and value.strip():
                            self._source_speaker_id = value
                            break
        self.source_label.setText(source_text)

        if speaker is not None:
            for channel_id in speaker.dsp_channel_ids:
                self.channel_combo.addItem(f"DSP {channel_id}", channel_id)
        self.channel_combo.blockSignals(False)
        self.confirm_mapping_checkbox.setChecked(False)

        if result is None:
            self.status_label.setText("В проекте нет сохранённых результатов AutoEQ.")
        elif speaker is None:
            self.status_label.setText("В конфигурации проекта нет доступных динамиков.")
        elif self._source_speaker_id is not None and self._source_speaker_id != speaker.speaker_id:
            self.status_label.setText(
                "Блокировка: метаданные исходного измерения указывают на другой динамик."
            )
        elif self._source_speaker_id is None:
            self.status_label.setText(
                "Связь исходного измерения с динамиком не подтверждена метаданными. "
                "Требуется ручное подтверждение соответствия."
            )
        else:
            self.status_label.setText("Динамик подтверждён метаданными исходного измерения.")
        self._update_state()

    def _mapping_valid(self) -> bool:
        result = self._selected_result()
        speaker = self._selected_speaker()
        if result is None or speaker is None or self.channel_combo.currentData() is None:
            return False
        if self._source_speaker_id is not None:
            return self._source_speaker_id == speaker.speaker_id
        return self.confirm_mapping_checkbox.isChecked()

    def _update_state(self, *_args) -> None:
        result = self._selected_result()
        valid_mapping = self._mapping_valid()
        valid_filters = result is not None and len(result.filters) > 0
        self.copy_button.setEnabled(valid_mapping and valid_filters)
        if result is not None:
            try:
                preview = BuildDspEqCopyPasteExport().execute_from_project_result(
                    channel_id="preview",
                    project_result=result,
                    maximum_filter_count=31,
                )
            except (TypeError, ValueError) as error:
                self.copy_button.setEnabled(False)
                self.status_label.setText(f"Экспорт заблокирован: {error}")
                self.headroom_label.setText("Рекомендация по preamp недоступна.")
                self.manual_label.setText("")
                return
            self.headroom_label.setText(format_dsp_eq_headroom_advisory(preview))
            self.manual_label.setText(format_dsp_manual_setup_checklist(preview))
        else:
            self.headroom_label.setText("Рекомендация по preamp: —")
            self.manual_label.setText("")

    def _copy_selected(self) -> None:
        if not self._mapping_valid():
            self.status_label.setText("Копирование заблокировано: подтвердите соответствие динамика.")
            return
        result = self._selected_result()
        channel_id = self.channel_combo.currentData()
        if result is None or channel_id is None:
            return
        try:
            export = BuildDspEqCopyPasteExport().execute_from_project_result(
                channel_id=str(channel_id),
                project_result=result,
                maximum_filter_count=31,
            )
            payload = format_dsp_eq_copy_paste(export)
            if not payload:
                self.status_label.setText("В результате нет PEQ-фильтров для копирования.")
                return
            from PySide6.QtWidgets import QApplication
            QApplication.clipboard().setText(payload)
        except (TypeError, ValueError) as error:
            self.status_label.setText(f"Экспорт заблокирован: {error}")
            return
        self.status_label.setText(
            f"Скопировано {len(export.filters)} PEQ-фильтров для DSP-канала {channel_id}. "
            "Кроссоверы, gain канала, фаза и задержка не включены."
        )
