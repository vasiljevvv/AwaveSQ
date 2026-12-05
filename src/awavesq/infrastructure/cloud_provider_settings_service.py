"""Composition adapter joining provider preferences, OS credentials and checks."""
from __future__ import annotations

from awavesq.application.agent.cloud_credentials import CloudProviderCredentials
from awavesq.application.agent.provider_preferences import CloudProviderPreferences
from awavesq.application.ports.ai_model import CloudProvider
from awavesq.application.ports.cloud_provider_settings import CloudProviderSettingsPort
from awavesq.application.ports.cloud_model_factory import CloudProviderCheckResult
from awavesq.application.use_cases.ai_provider_check import CheckCloudProviderConnection
from awavesq.infrastructure.cloud_model_factory import (
    ConfiguredCloudModelFactory,
    DeepSeekProviderSettings,
    GigaChatProviderSettings,
    YandexProviderSettings,
)
from awavesq.infrastructure.provider_preferences_json import (
    JsonCloudProviderPreferencesStore,
)


class CloudProviderSettingsService(CloudProviderSettingsPort):
    """Application-facing provider configuration service.

    Secrets are written only to CloudProviderCredentials. Preferences never
    receive or serialize credential values.
    """

    def __init__(
        self,
        *,
        preferences: JsonCloudProviderPreferencesStore,
        credentials: CloudProviderCredentials,
    ) -> None:
        self._preferences = preferences
        self._credentials = credentials

    def load_preferences(self) -> CloudProviderPreferences:
        return self._preferences.load()

    def save_preferences(self, preferences: CloudProviderPreferences) -> None:
        self._preferences.save(preferences)

    def credential_is_configured(self, provider: CloudProvider) -> bool:
        return self._credentials.is_configured(provider)

    def save_credential(self, provider: CloudProvider, secret: str) -> None:
        self._credentials.save(provider, secret)

    def delete_credential(self, provider: CloudProvider) -> None:
        self._credentials.delete(provider)

    def _model_factory(self) -> ConfiguredCloudModelFactory:
        preferences = self._preferences.load()
        return ConfiguredCloudModelFactory(
            credentials=self._credentials,
            yandex=YandexProviderSettings(
                folder_id=preferences.yandex_folder_id,
                model_uri=preferences.yandex_model_uri,
            ),
            gigachat=GigaChatProviderSettings(
                scope=preferences.gigachat_scope,
                model=preferences.gigachat_model,
            ),
            deepseek=DeepSeekProviderSettings(
                model=preferences.deepseek_model,
                thinking_enabled=preferences.deepseek_thinking_enabled,
            ),
        )

    async def check_connection(self, provider: CloudProvider) -> CloudProviderCheckResult:
        return await CheckCloudProviderConnection(self._model_factory()).execute(provider)


def build_windows_cloud_provider_settings_service() -> CloudProviderSettingsService:
    """Build the desktop provider service on Windows without insecure fallbacks."""
    from awavesq.infrastructure.windows_credentials import WindowsCredentialStore

    return CloudProviderSettingsService(
        preferences=JsonCloudProviderPreferencesStore(),
        credentials=CloudProviderCredentials(WindowsCredentialStore()),
    )
