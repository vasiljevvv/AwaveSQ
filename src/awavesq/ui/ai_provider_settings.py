"""PySide6 desktop settings widget for YandexGPT, GigaChat and DeepSeek."""
from __future__ import annotations

import asyncio
from dataclasses import replace

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from awavesq.application.agent.provider_preferences import CloudProviderPreferences
from awavesq.application.ports.ai_model import CloudProvider
from awavesq.application.ports.cloud_provider_settings import CloudProviderSettingsPort


class _ConnectionWorker(QThread):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        service: CloudProviderSettingsPort,
        provider: CloudProvider,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._provider = provider

    def run(self) -> None:
        try:
            result = asyncio.run(self._service.check_connection(self._provider))
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)
        else:
            self.completed.emit(result)


class CloudProviderSettingsWidget(QWidget):
    """Settings view; application logic is supplied through an application port."""

    def __init__(self, service: CloudProviderSettingsPort) -> None:
        super().__init__()
        self._service = service
        self._worker: _ConnectionWorker | None = None
        self.setObjectName("cloudProviderSettings")
        self.setMinimumWidth(560)

        root = QVBoxLayout(self)
        heading = QLabel("Облачные AI-провайдеры")
        heading.setObjectName("pageTitle")
        root.addWidget(heading)
        description = QLabel(
            "Выберите провайдера. Переключение выполняется только вручную; "
            "ключи хранятся отдельно в системном хранилище Windows."
        )
        description.setWordWrap(True)
        description.setObjectName("muted")
        root.addWidget(description)

        self.provider_combo = QComboBox()
        self.provider_combo.addItem("Не выбран", None)
        self.provider_combo.addItem("YandexGPT", CloudProvider.YANDEX)
        self.provider_combo.addItem("GigaChat", CloudProvider.GIGACHAT)
        self.provider_combo.addItem("DeepSeek", CloudProvider.DEEPSEEK)
        root.addWidget(QLabel("Выбранный провайдер"))
        root.addWidget(self.provider_combo)

        self.pages = QStackedWidget()
        empty_page = QWidget()
        empty_layout = QVBoxLayout(empty_page)
        empty_layout.addWidget(QLabel("Выберите провайдера для настройки."))
        self.pages.addWidget(empty_page)
        self._yandex_folder = QLineEdit()
        self._yandex_folder.setPlaceholderText("Идентификатор каталога Yandex Cloud")
        self._yandex_model = QLineEdit()
        self._yandex_model.setPlaceholderText("gpt://<folder-id>/yandexgpt/latest")
        yandex_page = QWidget()
        yandex_form = QFormLayout(yandex_page)
        yandex_form.addRow("Folder ID", self._yandex_folder)
        yandex_form.addRow("Model URI", self._yandex_model)
        self.pages.addWidget(yandex_page)

        self._giga_scope = QComboBox()
        self._giga_scope.addItem("Personal", "GIGACHAT_API_PERS")
        self._giga_scope.addItem("Business", "GIGACHAT_API_B2B")
        self._giga_scope.addItem("Corporate", "GIGACHAT_API_CORP")
        self._giga_model = QLineEdit()
        giga_page = QWidget()
        giga_form = QFormLayout(giga_page)
        giga_form.addRow("Scope", self._giga_scope)
        giga_form.addRow("Model", self._giga_model)
        self.pages.addWidget(giga_page)

        self._deepseek_model = QComboBox()
        self._deepseek_model.addItem("deepseek-flash")
        self._deepseek_model.addItem("deepseek-v4-pro")
        self._deepseek_thinking = QCheckBox("Включить thinking mode")
        deepseek_page = QWidget()
        deepseek_form = QFormLayout(deepseek_page)
        deepseek_form.addRow("Model", self._deepseek_model)
        deepseek_form.addRow("", self._deepseek_thinking)
        self.pages.addWidget(deepseek_page)
        root.addWidget(self.pages)

        self._credential = QLineEdit()
        self._credential.setEchoMode(QLineEdit.EchoMode.Password)
        self._credential.setPlaceholderText(
            "Вставьте API key / Authorization key; поле очищается после сохранения"
        )
        root.addWidget(QLabel("Новый ключ доступа"))
        root.addWidget(self._credential)

        self._credential_status = QLabel()
        self._credential_status.setObjectName("muted")
        root.addWidget(self._credential_status)

        actions = QHBoxLayout()
        self._save = QPushButton("Сохранить настройки")
        self._delete = QPushButton("Удалить сохранённый ключ")
        self._test = QPushButton("Проверить соединение")
        actions.addWidget(self._save)
        actions.addWidget(self._delete)
        actions.addWidget(self._test)
        root.addLayout(actions)

        self._status = QLabel()
        self._status.setWordWrap(True)
        self._status.setObjectName("status")
        root.addWidget(self._status)
        root.addStretch(1)

        self.provider_combo.currentIndexChanged.connect(self._provider_changed)
        self._save.clicked.connect(self._save_clicked)
        self._delete.clicked.connect(self._delete_clicked)
        self._test.clicked.connect(self._test_clicked)
        self._load()

        self.setStyleSheet(
            """
            QWidget#cloudProviderSettings { background: #111827; color: #e5e7eb; }
            QLabel#pageTitle { font-size: 22px; font-weight: 650; color: #f9fafb; }
            QLabel#muted { color: #9ca3af; }
            QLabel#status { color: #cbd5e1; padding-top: 8px; }
            QLineEdit, QComboBox {
                background: #1f2937; color: #f9fafb; border: 1px solid #374151;
                border-radius: 7px; padding: 8px;
            }
            QPushButton {
                background: #2563eb; color: white; border: 0; border-radius: 7px;
                padding: 9px 12px; font-weight: 600;
            }
            QPushButton:disabled { background: #374151; color: #9ca3af; }
            QStackedWidget { background: #182232; border-radius: 9px; padding: 10px; }
            """
        )

    def _provider(self) -> CloudProvider:
        value = self.provider_combo.currentData()
        if value is None:
            raise RuntimeError("Не выбран AI-провайдер.")
        try:
            return CloudProvider(str(value))
        except ValueError as exc:
            raise RuntimeError("Выбран неизвестный AI-провайдер.") from exc

    def _load(self) -> None:
        preferences = self._service.load_preferences()
        provider = preferences.selected_provider
        index = self.provider_combo.findData(provider.value if provider is not None else None)
        if index >= 0:
            self.provider_combo.setCurrentIndex(index)
        self._yandex_folder.setText(preferences.yandex_folder_id)
        self._yandex_model.setText(preferences.yandex_model_uri)
        self._giga_model.setText(preferences.gigachat_model)
        scope_index = self._giga_scope.findData(preferences.gigachat_scope)
        if scope_index >= 0:
            self._giga_scope.setCurrentIndex(scope_index)
        model_index = self._deepseek_model.findText(preferences.deepseek_model)
        if model_index < 0:
            self._deepseek_model.addItem(preferences.deepseek_model)
            model_index = self._deepseek_model.count() - 1
        self._deepseek_model.setCurrentIndex(model_index)
        self._deepseek_thinking.setChecked(preferences.deepseek_thinking_enabled)
        self._provider_changed()

    def _provider_changed(self) -> None:
        index = self.provider_combo.currentIndex()
        self.pages.setCurrentIndex(max(0, index))
        provider_value = self.provider_combo.currentData()
        selected = provider_value is not None
        self._delete.setEnabled(selected)
        self._test.setEnabled(selected)
        self._save.setEnabled(selected)
        if not selected:
            self._credential_status.setText("Провайдер не выбран. Автоматический выбор отключён.")
            self._credential.clear()
            self._status.clear()
            return
        provider = CloudProvider(str(provider_value))
        configured = self._service.credential_is_configured(provider)
        self._credential_status.setText(
            "Ключ сохранён в Windows Credential Manager."
            if configured
            else "Ключ для этого провайдера не сохранён."
        )
        self._credential.clear()
        self._status.clear()

    def _current_preferences(self) -> CloudProviderPreferences:
        old = self._service.load_preferences()
        provider = self._provider()
        return replace(
            old,
            selected_provider=provider,
            yandex_folder_id=self._yandex_folder.text().strip(),
            yandex_model_uri=self._yandex_model.text().strip(),
            gigachat_scope=str(self._giga_scope.currentData()),
            gigachat_model=self._giga_model.text().strip(),
            deepseek_model=self._deepseek_model.currentText().strip(),
            deepseek_thinking_enabled=self._deepseek_thinking.isChecked(),
        )

    def _save_configuration(self) -> CloudProvider:
        provider = self._provider()
        self._service.save_preferences(self._current_preferences())
        secret = self._credential.text()
        if secret:
            self._service.save_credential(provider, secret)
            self._credential.clear()
        self._provider_changed()
        return provider

    def _save_clicked(self) -> None:
        try:
            self._save_configuration()
        except Exception as exc:
            self._status.setText(f"Ошибка сохранения: {exc}")
            return
        self._status.setText("Настройки сохранены. Секреты не записываются в файл настроек.")

    def _delete_clicked(self) -> None:
        provider = self._provider()
        try:
            self._service.delete_credential(provider)
        except Exception as exc:
            self._status.setText(f"Ошибка удаления ключа: {exc}")
            return
        self._provider_changed()
        self._status.setText("Ключ выбранного провайдера удалён из системного хранилища.")

    def _test_clicked(self) -> None:
        try:
            provider = self._save_configuration()
        except Exception as exc:
            self._status.setText(f"Сначала исправьте настройки: {exc}")
            return
        self._set_busy(True)
        self._status.setText("Проверка соединения…")
        self._worker = _ConnectionWorker(self._service, provider, self)
        self._worker.completed.connect(self._connection_succeeded)
        self._worker.failed.connect(self._connection_failed)
        self._worker.finished.connect(lambda: self._set_busy(False))
        self._worker.start()

    def _connection_succeeded(self, result: object) -> None:
        model_id = getattr(result, "model_id", "unknown")
        latency = getattr(result, "latency_seconds", 0.0)
        self._status.setText(
            f"Соединение установлено. Модель: {model_id}; задержка: {latency:.2f} с."
        )

    def _connection_failed(self, message: str) -> None:
        self._status.setText(f"Проверка не пройдена: {message}")

    def _set_busy(self, busy: bool) -> None:
        self._save.setDisabled(busy)
        self._delete.setDisabled(busy)
        self._test.setDisabled(busy)
        self.provider_combo.setDisabled(busy)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait()
        super().closeEvent(event)
