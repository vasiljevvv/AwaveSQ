from __future__ import annotations

import asyncio

from awavesq.application.agent.provider_preferences import CloudProviderPreferences
from awavesq.application.ports.ai_model import CloudProvider
from awavesq.application.ports.cloud_model_factory import CloudProviderCheckResult
from awavesq.infrastructure.cloud_provider_settings_service import (
    CloudProviderSettingsService,
)
from awavesq.infrastructure.provider_preferences_json import (
    JsonCloudProviderPreferencesStore,
)


class MemoryCredentialStore:
    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}

    def get_secret(self, service: str, account: str) -> str | None:
        return self.values.get((service, account))

    def set_secret(self, service: str, account: str, secret: str) -> None:
        self.values[(service, account)] = secret

    def delete_secret(self, service: str, account: str) -> None:
        self.values.pop((service, account), None)


def build_service(tmp_path) -> tuple[CloudProviderSettingsService, MemoryCredentialStore]:
    from awavesq.application.agent.cloud_credentials import CloudProviderCredentials

    store = MemoryCredentialStore()
    service = CloudProviderSettingsService(
        preferences=JsonCloudProviderPreferencesStore(tmp_path / "cloud.json"),
        credentials=CloudProviderCredentials(store),  # type: ignore[arg-type]
    )
    return service, store


def test_settings_service_keeps_preferences_and_credentials_separate(tmp_path) -> None:
    service, vault = build_service(tmp_path)
    preferences = CloudProviderPreferences(
        selected_provider=CloudProvider.DEEPSEEK,
        deepseek_model="deepseek-v4-pro",
    )

    service.save_preferences(preferences)
    service.save_credential(CloudProvider.DEEPSEEK, "private-api-key")

    assert service.load_preferences() == preferences
    assert service.credential_is_configured(CloudProvider.DEEPSEEK)
    settings_text = (tmp_path / "cloud.json").read_text(encoding="utf-8")
    assert "private-api-key" not in settings_text
    assert vault.values[("AwaveSQ.CloudAI", "deepseek")] == "private-api-key"


def test_settings_service_deletes_only_selected_provider_credential(tmp_path) -> None:
    service, _ = build_service(tmp_path)
    service.save_credential(CloudProvider.YANDEX, "yandex-key")
    service.save_credential(CloudProvider.GIGACHAT, "gigachat-key")

    service.delete_credential(CloudProvider.YANDEX)

    assert not service.credential_is_configured(CloudProvider.YANDEX)
    assert service.credential_is_configured(CloudProvider.GIGACHAT)


def test_settings_service_connection_check_uses_explicit_provider(
    tmp_path, monkeypatch
) -> None:
    from awavesq.application.use_cases.ai_provider_check import CheckCloudProviderConnection

    observed: list[CloudProvider] = []

    async def fake_execute(self, provider: CloudProvider) -> CloudProviderCheckResult:
        observed.append(provider)
        return CloudProviderCheckResult(provider, "deepseek-test", 0.125)

    monkeypatch.setattr(CheckCloudProviderConnection, "execute", fake_execute)
    service, _ = build_service(tmp_path)
    service.save_preferences(
        CloudProviderPreferences(
            selected_provider=CloudProvider.DEEPSEEK,
            deepseek_model="deepseek-flash",
        )
    )

    result = asyncio.run(service.check_connection(CloudProvider.DEEPSEEK))

    assert result == CloudProviderCheckResult(
        CloudProvider.DEEPSEEK, "deepseek-test", 0.125
    )
    assert observed == [CloudProvider.DEEPSEEK]
