from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from awavesq.application.agent.provider_preferences import CloudProviderPreferences
from awavesq.application.ports.ai_model import CloudProvider
from awavesq.application.ports.cloud_model_factory import CloudProviderCheckResult
from awavesq.ui.ai_provider_settings import CloudProviderSettingsWidget


class FakeSettingsService:
    def __init__(self) -> None:
        self.preferences = CloudProviderPreferences()
        self.secrets: dict[CloudProvider, str] = {}
        self.checked: list[CloudProvider] = []

    def load_preferences(self) -> CloudProviderPreferences:
        return self.preferences

    def save_preferences(self, preferences: CloudProviderPreferences) -> None:
        self.preferences = preferences

    def credential_is_configured(self, provider: CloudProvider) -> bool:
        return provider in self.secrets

    def save_credential(self, provider: CloudProvider, secret: str) -> None:
        self.secrets[provider] = secret

    def delete_credential(self, provider: CloudProvider) -> None:
        self.secrets.pop(provider, None)

    async def check_connection(self, provider: CloudProvider) -> CloudProviderCheckResult:
        self.checked.append(provider)
        return CloudProviderCheckResult(provider, "ui-smoke-model", 0.01)


@pytest.fixture
def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_settings_widget_starts_with_no_provider_selected(application) -> None:
    service = FakeSettingsService()
    widget = CloudProviderSettingsWidget(service)

    assert widget.provider_combo.currentData() is None
    assert widget._save.isEnabled() is False
    assert widget._test.isEnabled() is False
    assert service.preferences.selected_provider is None

    widget.close()


def test_settings_widget_saves_provider_options_and_secret_separately(application) -> None:
    service = FakeSettingsService()
    widget = CloudProviderSettingsWidget(service)
    widget.provider_combo.setCurrentIndex(3)
    widget._deepseek_model.setCurrentText("deepseek-v4-pro")
    widget._deepseek_thinking.setChecked(False)
    widget._credential.setText("ui-test-secret")

    widget._save.click()

    assert service.preferences.selected_provider is CloudProvider.DEEPSEEK
    assert service.preferences.deepseek_model == "deepseek-v4-pro"
    assert service.preferences.deepseek_thinking_enabled is False
    assert service.secrets == {CloudProvider.DEEPSEEK: "ui-test-secret"}
    assert widget._credential.text() == ""

    widget.close()


def test_settings_widget_connection_test_runs_without_blocking_event_loop(application) -> None:
    service = FakeSettingsService()
    widget = CloudProviderSettingsWidget(service)
    widget.provider_combo.setCurrentIndex(3)
    service.save_credential(CloudProvider.DEEPSEEK, "stored-secret")

    loop = QEventLoop()
    widget._test.click()
    assert widget._worker is not None
    poll = QTimer()
    poll.setInterval(10)
    poll.timeout.connect(
        lambda: loop.quit() if "ui-smoke-model" in widget._status.text() else None
    )
    poll.start()
    QTimer.singleShot(5_000, loop.quit)
    loop.exec()
    poll.stop()

    assert service.checked == [CloudProvider.DEEPSEEK]
    assert "ui-smoke-model" in widget._status.text()
    widget.close()
