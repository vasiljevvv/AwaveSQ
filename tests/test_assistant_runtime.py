from __future__ import annotations

import asyncio

from awavesq.application.agent.cloud_credentials import CloudProviderCredentials
from awavesq.application.agent.policy import AgentMode
from awavesq.application.agent.tool_dispatcher import ToolCallDispatcher
from awavesq.application.agent.tool_executor import ToolAuditEvent, ToolExecutor
from awavesq.application.agent.tool_registry import ToolRegistry
from awavesq.application.agent.provider_preferences import CloudProviderPreferences
from awavesq.application.ports.ai_model import (
    CloudProvider,
    DataSensitivity,
    ModelBackend,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RoutePreference,
)
from awavesq.infrastructure.assistant_runtime import AssistantRuntimeFactory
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


class RecordingAudit:
    async def append(self, event: ToolAuditEvent) -> None:
        return None


class FakeLocalModel:
    async def complete(self, request: ModelRequest) -> ModelResponse:
        return ModelResponse(ModelBackend.LOCAL, "local-test", text="local response")


class FakeTransport:
    def request(self, **kwargs: object) -> bytes:
        return (
            b'{"choices":[{"message":{"role":"assistant","content":"cloud response"}}],'
            b'"model":"deepseek-runtime-test"}'
        )


def build_factory(tmp_path, *, local_model=None):
    preferences = JsonCloudProviderPreferencesStore(tmp_path / "settings.json")
    vault = MemoryCredentialStore()
    credentials = CloudProviderCredentials(vault)  # type: ignore[arg-type]
    registry = ToolRegistry()
    dispatcher = ToolCallDispatcher(ToolExecutor(registry, RecordingAudit()))
    factory = AssistantRuntimeFactory(
        preferences=preferences,
        credentials=credentials,
        registry=registry,
        dispatcher=dispatcher,
        local_model=local_model,
        transport=FakeTransport(),  # type: ignore[arg-type]
    )
    return factory, preferences, credentials


def test_runtime_uses_only_the_persisted_explicit_cloud_provider(tmp_path) -> None:
    factory, preferences, credentials = build_factory(tmp_path)
    preferences.save(
        CloudProviderPreferences(
            selected_provider=CloudProvider.DEEPSEEK,
            deepseek_model="deepseek-flash",
        )
    )
    credentials.save(CloudProvider.DEEPSEEK, "deepseek-secret")

    runtime = factory.build()
    result = asyncio.run(
        runtime.execute(
            (ModelMessage("user", "Hello."),),
            preference=RoutePreference.CLOUD_PREFERRED,
            sensitivity=DataSensitivity.STANDARD,
            mode=AgentMode.OBSERVER,
        )
    )

    assert runtime.selected_provider is CloudProvider.DEEPSEEK
    assert runtime.availability.cloud is True
    assert result.provider is CloudProvider.DEEPSEEK
    assert result.response.model_id == "deepseek-runtime-test"


def test_runtime_uses_local_if_selected_cloud_provider_has_no_key(tmp_path) -> None:
    factory, preferences, _ = build_factory(tmp_path, local_model=FakeLocalModel())
    preferences.save(
        CloudProviderPreferences(selected_provider=CloudProvider.DEEPSEEK)
    )

    runtime = factory.build()
    result = asyncio.run(
        runtime.execute(
            (ModelMessage("user", "Use local fallback."),),
            preference=RoutePreference.CLOUD_PREFERRED,
            sensitivity=DataSensitivity.STANDARD,
            mode=AgentMode.OBSERVER,
        )
    )

    assert runtime.selected_provider is CloudProvider.DEEPSEEK
    assert runtime.availability.cloud is False
    assert runtime.availability.local is True
    assert result.backend is ModelBackend.LOCAL
    assert result.provider is None


def test_runtime_refuses_to_auto_select_provider_even_if_key_exists(tmp_path) -> None:
    factory, _, credentials = build_factory(tmp_path)
    credentials.save(CloudProvider.DEEPSEEK, "saved-but-not-selected")
    try:
        factory.build()
    except RuntimeError as exc:
        assert "No AI model is configured" in str(exc)
    else:
        raise AssertionError("Expected missing model configuration to fail.")
