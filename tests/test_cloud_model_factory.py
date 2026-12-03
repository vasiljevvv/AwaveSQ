from __future__ import annotations

import asyncio
import pytest

from awavesq.application.agent.cloud_credentials import CloudProviderCredentials
from awavesq.application.ports.ai_model import (
    CloudProvider,
    ModelBackend,
    ModelMessage,
    ModelRequest,
    ModelResponse,
)
from awavesq.application.use_cases.ai_provider_check import CheckCloudProviderConnection
from awavesq.infrastructure.ai_providers import (
    DeepSeekModel,
    GigaChatModel,
    YandexAIModel,
)
from awavesq.infrastructure.cloud_model_factory import (
    ConfiguredCloudModelFactory,
    DeepSeekProviderSettings,
    GigaChatProviderSettings,
    YandexProviderSettings,
)


class MemoryCredentials:
    def __init__(self) -> None:
        self.data: dict[CloudProvider, str] = {}

    def get_secret(self, service: str, account: str) -> str | None:
        return self.data.get(CloudProvider(account))

    def set_secret(self, service: str, account: str, secret: str) -> None:
        self.data[CloudProvider(account)] = secret

    def delete_secret(self, service: str, account: str) -> None:
        self.data.pop(CloudProvider(account), None)


class FakeTransport:
    def request(self, **kwargs: object) -> bytes:
        return b'{"choices":[{"message":{"role":"assistant","content":"OK"}}],"model":"test-model"}'


class FakeModel:
    async def complete(self, request: ModelRequest) -> ModelResponse:
        assert request.tools == ()
        assert request.messages == (ModelMessage("user", "Reply with the single word OK."),)
        return ModelResponse(ModelBackend.CLOUD, "test-model", text="OK")


class FakeFactory:
    def create(self, provider: CloudProvider) -> FakeModel:
        assert provider is CloudProvider.DEEPSEEK
        return FakeModel()


def test_factory_constructs_each_explicit_provider() -> None:
    store = MemoryCredentials()
    for provider in CloudProvider:
        store.set_secret("AwaveSQ.CloudAI", provider.value, provider.value + "-secret")
    credentials = CloudProviderCredentials(store)  # type: ignore[arg-type]
    factory = ConfiguredCloudModelFactory(
        credentials=credentials,
        yandex=YandexProviderSettings("folder", "gpt://folder/yandexgpt/latest"),
        gigachat=GigaChatProviderSettings(),
        deepseek=DeepSeekProviderSettings(),
        transport=FakeTransport(),  # type: ignore[arg-type]
    )

    assert isinstance(factory.create(CloudProvider.YANDEX), YandexAIModel)
    assert isinstance(factory.create(CloudProvider.GIGACHAT), GigaChatModel)
    assert isinstance(factory.create(CloudProvider.DEEPSEEK), DeepSeekModel)


def test_factory_fails_closed_when_selected_provider_key_is_missing() -> None:
    credentials = CloudProviderCredentials(MemoryCredentials())  # type: ignore[arg-type]
    factory = ConfiguredCloudModelFactory(
        credentials=credentials,
        yandex=YandexProviderSettings("folder", "gpt://folder/yandexgpt/latest"),
    )
    with pytest.raises(RuntimeError, match="deepseek"):
        factory.create(CloudProvider.DEEPSEEK)


def test_connectivity_check_uses_only_synthetic_prompt_and_returns_latency() -> None:
    async def scenario() -> None:
        result = await CheckCloudProviderConnection(FakeFactory()).execute(
            CloudProvider.DEEPSEEK
        )
        assert result.provider is CloudProvider.DEEPSEEK
        assert result.model_id == "test-model"
        assert result.latency_seconds >= 0

    asyncio.run(scenario())
