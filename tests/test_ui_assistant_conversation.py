from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from awavesq.application.agent.assistant import AssistantTurnResult
from awavesq.application.agent.policy import AgentMode
from awavesq.application.ports.ai_model import (
    CloudProvider,
    ModelBackend,
    ModelMessage,
    ModelResponse,
)
from awavesq.ui.assistant_conversation import AssistantConversationWidget


class FakeConversationService:
    def __init__(self, *, failure: Exception | None = None) -> None:
        self.failure = failure
        self.calls: list[tuple[tuple[ModelMessage, ...], AgentMode, bool]] = []

    async def send(
        self,
        messages: tuple[ModelMessage, ...],
        *,
        mode: AgentMode,
        allow_cloud: bool,
    ) -> AssistantTurnResult:
        self.calls.append((messages, mode, allow_cloud))
        if self.failure is not None:
            raise self.failure
        backend = ModelBackend.CLOUD if allow_cloud else ModelBackend.LOCAL
        return AssistantTurnResult(
            mode=mode,
            backend=backend,
            provider=CloudProvider.YANDEX if allow_cloud else None,
            response=ModelResponse(
                backend=backend,
                model_id="test-model",
                text="Ответ тестовой модели",
            ),
            tool_results=(),
        )


@pytest.fixture
def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _wait_for(widget: AssistantConversationWidget, marker: str) -> None:
    loop = QEventLoop()
    poll = QTimer()
    poll.setInterval(10)
    poll.timeout.connect(
        lambda: loop.quit()
        if marker in widget.transcript.toPlainText()
        and widget._worker is not None
        and widget._worker.isFinished()
        else None
    )
    poll.start()
    QTimer.singleShot(5_000, loop.quit)
    loop.exec()
    poll.stop()


def test_assistant_chat_requires_explicit_cloud_consent(application) -> None:
    service = FakeConversationService()
    widget = AssistantConversationWidget(service)

    assert widget.route_combo.currentData() == "local"
    assert widget.allow_cloud.isChecked() is False
    assert widget.send_button.isEnabled() is False

    widget.message_input.setText("Проверь настройки")
    assert widget.send_button.isEnabled() is True
    widget.route_combo.setCurrentIndex(1)
    assert widget.send_button.isEnabled() is False
    widget.allow_cloud.setChecked(True)
    assert widget.send_button.isEnabled() is True
    widget.mode_combo.setCurrentIndex(1)
    widget.send_button.click()
    _wait_for(widget, "Ответ тестовой модели")

    assert len(service.calls) == 1
    messages, mode, allow_cloud = service.calls[0]
    assert messages == (ModelMessage(role="user", content="Проверь настройки"),)
    assert mode is AgentMode.ADVISOR
    assert allow_cloud is True
    assert "Ответ тестовой модели" in widget.transcript.toPlainText()
    assert widget.allow_cloud.isChecked() is False

    widget.clear_button.click()
    assert widget.transcript.toPlainText() == ""

    widget.close()


def test_assistant_chat_does_not_display_exception_details(application) -> None:
    service = FakeConversationService(failure=RuntimeError("secret-token-should-not-leak"))
    widget = AssistantConversationWidget(service)
    widget.route_combo.setCurrentIndex(1)
    widget.allow_cloud.setChecked(True)
    widget.message_input.setText("Hello")
    widget.send_button.click()
    _wait_for(widget, "RuntimeError")

    transcript = widget.transcript.toPlainText()
    assert "RuntimeError" in transcript
    assert "secret-token-should-not-leak" not in transcript

    widget.close()



def test_assistant_chat_uses_local_mode_without_cloud_consent(application) -> None:
    service = FakeConversationService()
    widget = AssistantConversationWidget(service)
    widget.message_input.setText("Анализируй АЧХ")
    assert widget.send_button.isEnabled()
    widget.send_button.click()
    _wait_for(widget, "Ответ тестовой модели")

    assert len(service.calls) == 1
    _, _, allow_cloud = service.calls[0]
    assert allow_cloud is False
    assert "Ответ тестовой модели" in widget.transcript.toPlainText()
    widget.close()
