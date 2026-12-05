"""Construct cloud adapters from non-secret settings and OS-stored credentials."""
from __future__ import annotations

from dataclasses import dataclass

from awavesq.application.agent.cloud_credentials import CloudProviderCredentials
from awavesq.application.ports.ai_model import AIModelPort, CloudProvider
from awavesq.infrastructure.ai_providers import (
    DeepSeekConfig,
    DeepSeekModel,
    GigaChatConfig,
    GigaChatModel,
    HttpTransport,
    YandexAIConfig,
    YandexAIModel,
)


@dataclass(frozen=True, slots=True)
class YandexProviderSettings:
    folder_id: str
    model_uri: str
    endpoint: str = "https://ai.api.cloud.yandex.net"
    timeout_seconds: float = 60.0


@dataclass(frozen=True, slots=True)
class GigaChatProviderSettings:
    scope: str = "GIGACHAT_API_PERS"
    model: str = "GigaChat-2"
    api_endpoint: str = "https://api.giga.chat"
    oauth_endpoint: str = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    timeout_seconds: float = 60.0


@dataclass(frozen=True, slots=True)
class DeepSeekProviderSettings:
    model: str = "deepseek-flash"
    endpoint: str = "https://api.deepseek.com"
    timeout_seconds: float = 60.0
    thinking_enabled: bool = True


class ConfiguredCloudModelFactory:
    """Fail-closed factory; it never substitutes a different provider."""

    def __init__(
        self,
        *,
        credentials: CloudProviderCredentials,
        yandex: YandexProviderSettings,
        gigachat: GigaChatProviderSettings = GigaChatProviderSettings(),
        deepseek: DeepSeekProviderSettings = DeepSeekProviderSettings(),
        transport: HttpTransport | None = None,
    ) -> None:
        self._credentials = credentials
        self._settings = {
            CloudProvider.YANDEX: yandex,
            CloudProvider.GIGACHAT: gigachat,
            CloudProvider.DEEPSEEK: deepseek,
        }
        self._transport = transport

    def create(self, provider: CloudProvider) -> AIModelPort:
        if not isinstance(provider, CloudProvider):
            raise TypeError("provider must be a CloudProvider.")
        secret = self._credentials.load(provider)
        if secret is None:
            raise RuntimeError(f"No API credential is stored for {provider.value}.")
        settings = self._settings[provider]
        if provider is CloudProvider.YANDEX:
            if not isinstance(settings, YandexProviderSettings):
                raise TypeError("Yandex settings have an invalid type.")
            config = YandexAIConfig(
                api_key=secret,
                folder_id=settings.folder_id,
                model_uri=settings.model_uri,
                endpoint=settings.endpoint,
                timeout_seconds=settings.timeout_seconds,
            )
            return YandexAIModel(config, transport=self._transport)
        if provider is CloudProvider.GIGACHAT:
            if not isinstance(settings, GigaChatProviderSettings):
                raise TypeError("GigaChat settings have an invalid type.")
            config = GigaChatConfig(
                authorization_key=secret,
                scope=settings.scope,
                model=settings.model,
                api_endpoint=settings.api_endpoint,
                oauth_endpoint=settings.oauth_endpoint,
                timeout_seconds=settings.timeout_seconds,
            )
            return GigaChatModel(config, transport=self._transport)
        if not isinstance(settings, DeepSeekProviderSettings):
            raise TypeError("DeepSeek settings have an invalid type.")
        config = DeepSeekConfig(
            api_key=secret,
            model=settings.model,
            endpoint=settings.endpoint,
            timeout_seconds=settings.timeout_seconds,
            thinking_enabled=settings.thinking_enabled,
        )
        return DeepSeekModel(config, transport=self._transport)
