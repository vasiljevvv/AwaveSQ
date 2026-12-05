"""Consent-gated text conversation widget for the AwaveSQ assistant."""
from __future__ import annotations

import asyncio

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from awavesq.application.agent.assistant import AssistantTurnResult
from awavesq.application.agent.policy import AgentMode
from awavesq.application.ports.ai_model import ModelMessage
from awavesq.application.ports.assistant_conversation import AssistantConversationPort


class _ConversationWorker(QThread):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        service: AssistantConversationPort,
        messages: tuple[ModelMessage, ...],
        mode: AgentMode,
        allow_cloud: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._messages = messages
        self._mode = mode
        self._allow_cloud = allow_cloud

    def run(self) -> None:
        try:
            result = asyncio.run(
                self._service.send(
                    self._messages,
                    mode=self._mode,
                    allow_cloud=self._allow_cloud,
                )
            )
        except Exception as exc:
            self.failed.emit(type(exc).__name__)
        else:
            self.completed.emit(result)


class AssistantConversationWidget(QWidget):
    """Text chat with local-only default and explicit cloud transmission consent."""

    def __init__(self, service: AssistantConversationPort) -> None:
        super().__init__()
        self._service = service
        self._messages: list[ModelMessage] = []
        self._worker: _ConversationWorker | None = None

        root = QVBoxLayout(self)
        heading = QLabel("AI-ассистент")
        heading.setObjectName("pageTitle")
        root.addWidget(heading)

        privacy = QLabel(
            "По умолчанию используется локальная модель Ollama (127.0.0.1:11434, "
            "qwen3:8b). В локальном режиме данные не отправляются в облако. Для "
            "облачного режима требуется отдельное явное согласие; туда передаются "
            "текст сообщения и история диалога. Данные проекта автоматически не прикрепляются."
        )
        privacy.setWordWrap(True)
        privacy.setObjectName("muted")
        root.addWidget(privacy)

        self.transcript = QPlainTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setPlaceholderText("История диалога появится здесь.")
        root.addWidget(self.transcript, 1)

        controls = QHBoxLayout()
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Observer — чтение", AgentMode.OBSERVER.value)
        self.mode_combo.addItem("Advisor — предложения", AgentMode.ADVISOR.value)
        self.mode_combo.addItem("Executor — подтверждаемые действия", AgentMode.EXECUTOR.value)
        controls.addWidget(QLabel("Режим"))
        controls.addWidget(self.mode_combo)
        controls.addStretch(1)
        root.addLayout(controls)
        self.mode_info = QLabel()
        self.mode_info.setWordWrap(True)
        self.mode_info.setObjectName("muted")
        root.addWidget(self.mode_info)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()

        route_row = QHBoxLayout()
        self.route_combo = QComboBox()
        self.route_combo.addItem("Локальная модель Ollama", "local")
        self.route_combo.addItem("Облачный провайдер", "cloud")
        route_row.addWidget(QLabel("Модель"))
        route_row.addWidget(self.route_combo)
        route_row.addStretch(1)
        root.addLayout(route_row)

        consent_row = QHBoxLayout()
        self.allow_cloud = QCheckBox(
            "Разрешить передачу переписки выбранному облачному провайдеру"
        )
        self.allow_cloud.setChecked(False)
        self.clear_button = QPushButton("Очистить диалог")
        consent_row.addWidget(self.allow_cloud, 1)
        consent_row.addWidget(self.clear_button)
        root.addLayout(consent_row)

        composer = QHBoxLayout()
        self.message_input = QLineEdit()
        self.message_input.setPlaceholderText("Введите сообщение…")
        self.send_button = QPushButton("Отправить")
        composer.addWidget(self.message_input, 1)
        composer.addWidget(self.send_button)
        root.addLayout(composer)

        self.status = QLabel(
            "Локальный режим: Ollama должна быть запущена, модель qwen3:8b должна быть загружена."
        )
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        self.allow_cloud.toggled.connect(self._consent_changed)
        self.route_combo.currentIndexChanged.connect(self._route_changed)
        self.message_input.textChanged.connect(self._update_send_state)
        self.message_input.returnPressed.connect(self._send)
        self.send_button.clicked.connect(self._send)
        self.clear_button.clicked.connect(self._clear_conversation)
        self._route_changed()
        self._update_send_state()

    def _clear_conversation(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._messages.clear()
        self.transcript.clear()
        self.status.setText("История диалога очищена и не сохраняется в проекте.")

    def _mode_changed(self) -> None:
        mode = AgentMode(str(self.mode_combo.currentData()))
        descriptions = {
            AgentMode.OBSERVER: (
                "Observer: чтение. В облачном режиме инструменты чтения проекта не "
                "передаются; контекст проекта автоматически не отправляется."
            ),
            AgentMode.ADVISOR: (
                "Advisor: предложения изменений пока не реализованы. Этот режим не "
                "создаёт и не применяет DSP-настройки."
            ),
            AgentMode.EXECUTOR: (
                "Executor: запись в DSP и нативный адаптер Awave A10D не реализованы. "
                "Изменить параметры процессора из этого окна невозможно."
            ),
        }
        self.mode_info.setText(descriptions[mode])

    def _route_changed(self) -> None:
        cloud = self.route_combo.currentData() == "cloud"
        self.allow_cloud.setVisible(cloud)
        if cloud:
            self.status.setText(
                "Облачный режим выбран. Передача запрещена, пока вы не дадите согласие."
            )
        else:
            self.status.setText(
                "Локальный режим: Ollama должна быть запущена, модель qwen3:8b должна быть загружена."
            )
        self._update_send_state()

    def _consent_changed(self, allowed: bool) -> None:
        self._update_send_state()
        if allowed and self.route_combo.currentData() == "cloud":
            self.status.setText(
                "Облачная отправка разрешена. Переписка будет передаваться выбранному провайдеру."
            )
        elif self.route_combo.currentData() == "cloud":
            self.status.setText("Облачный режим выбран. Передача запрещена без согласия.")

    def _update_send_state(self) -> None:
        cloud = self.route_combo.currentData() == "cloud"
        enabled = (
            (not cloud or self.allow_cloud.isChecked())
            and bool(self.message_input.text().strip())
            and not (self._worker is not None and self._worker.isRunning())
        )
        busy = self._worker is not None and self._worker.isRunning()
        self.send_button.setEnabled(enabled)
        self.message_input.setEnabled(not busy)
        self.clear_button.setEnabled(not busy)

    def _send(self) -> None:
        cloud = self.route_combo.currentData() == "cloud"
        if cloud and not self.allow_cloud.isChecked():
            self.status.setText("Сначала явно разрешите отправку в облако.")
            return
        content = self.message_input.text().strip()
        if not content or (self._worker is not None and self._worker.isRunning()):
            return
        self._messages.append(ModelMessage(role="user", content=content))
        self.transcript.appendPlainText(f"Вы: {content}")
        self.message_input.clear()
        mode = AgentMode(str(self.mode_combo.currentData()))
        self._worker = _ConversationWorker(
            self._service,
            tuple(self._messages),
            mode,
            cloud,
            self,
        )
        self._worker.completed.connect(self._turn_completed)
        self._worker.failed.connect(self._turn_failed)
        self._worker.finished.connect(self._update_send_state)
        if cloud:
            self.allow_cloud.setChecked(False)
        self.send_button.setDisabled(True)
        self.message_input.setDisabled(True)
        self.status.setText("Ожидание ответа…")
        self._worker.start()

    def _turn_completed(self, result: object) -> None:
        if not isinstance(result, AssistantTurnResult):
            self.status.setText("Ошибка ответа: InvalidAssistantResult")
            return
        response_text = result.response.text.strip()
        if response_text:
            self.transcript.appendPlainText(f"Ассистент: {response_text}")
            self._messages.append(ModelMessage(role="assistant", content=response_text))
        for tool_result in result.tool_results:
            self.transcript.appendPlainText(
                f"Инструмент {tool_result.tool_name}: {tool_result.status.value}"
            )
        self.status.setText(
            f"Провайдер: {result.provider.value if result.provider else 'локальная модель'}; "
            f"режим: {result.mode.value}. Инструменты не запускают автоматический "
            "следующий ход модели."
        )

    def _turn_failed(self, error_type: str) -> None:
        self.transcript.appendPlainText(f"Ошибка запроса: {error_type}")
        if self.route_combo.currentData() == "local":
            self.status.setText(
                "Локальный запрос не выполнен. Проверьте, что Ollama запущена "
                "на 127.0.0.1:11434 и модель qwen3:8b загружена."
            )
        else:
            self.status.setText(
                "Облачный запрос не выполнен. Проверьте выбранного провайдера, "
                "ключ доступа и соединение."
            )

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait()
        super().closeEvent(event)
