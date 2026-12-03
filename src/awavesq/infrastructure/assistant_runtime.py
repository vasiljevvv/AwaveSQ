"""Desktop composition root for the configured hybrid assistant runtime."""
from __future__ import annotations

from dataclasses import dataclass

from awavesq.application.agent.assistant import (
    AssistantTurnResult,
    RunAssistantTurn,
)
from awavesq.application.agent.cloud_credentials import CloudProviderCredentials
from awavesq.application.agent.tool_dispatcher import ToolCallDispatcher
from awavesq.application.agent.tool_registry import ToolRegistry
from awavesq.application.ports.ai_model import (
    AIModelPort,
    BackendAvailability,
    CloudProvider,
    DataSensitivity,
    ModelBackend,
    ModelMessage,
    RoutePreference,
)
from awavesq.application.ports.provider_preferences import CloudProviderPreferencesPort
from awavesq.application.agent.policy import AgentMode
from awavesq.infrastructure.ai_providers import HttpTransport
from awavesq.infrastructure.cloud_model_factory import (
    ConfiguredCloudModelFactory,
    DeepSeekProviderSettings,
    GigaChatProviderSettings,
    YandexProviderSettings,
)


@dataclass(frozen=True, slots=True)
class AssistantRuntime:
    """A fully composed assistant and the explicit provider selection it uses."""

    assistant: RunAssistantTurn
    selected_provider: CloudProvider | None
    availability: BackendAvailability

    async def execute(
        self,
        messages: tuple[ModelMessage, ...],
        *,
        preference: RoutePreference,
        sensitivity: DataSensitivity,
        mode: AgentMode,
        response_token_limit: int = 2_000,
    ) -> AssistantTurnResult:
        return await self.assistant.execute(
            messages,
            preference=preference,
            sensitivity=sensitivity,
            availability=self.availability,
            mode=mode,
            provider=self.selected_provider,
            response_token_limit=response_token_limit,
        )


class AssistantRuntimeFactory:
    """Compose the assistant from persisted preferences and available adapters.

    Only the explicitly selected cloud provider is instantiated. A missing
    credential marks cloud unavailable; a configured local adapter may still be
    used under the privacy policy. No other cloud provider is attempted as fallback.
    """

    def __init__(
        self,
        *,
        preferences: CloudProviderPreferencesPort,
        credentials: CloudProviderCredentials,
        registry: ToolRegistry,
        dispatcher: ToolCallDispatcher,
        local_model: AIModelPort | None = None,
        transport: HttpTransport | None = None,
    ) -> None:
        self._preferences = preferences
        self._credentials = credentials
        self._registry = registry
        self._dispatcher = dispatcher
        self._local_model = local_model
        self._transport = transport

    def build(self) -> AssistantRuntime:
        settings = self._preferences.load()
        models: dict[ModelBackend | CloudProvider, AIModelPort] = {}
        if self._local_model is not None:
            models[ModelBackend.LOCAL] = self._local_model

        provider = settings.selected_provider
        cloud_available = False
        if provider is not None and self._credentials.is_configured(provider):
            cloud_available = True
            factory = ConfiguredCloudModelFactory(
                credentials=self._credentials,
                yandex=YandexProviderSettings(
                    folder_id=settings.yandex_folder_id,
                    model_uri=settings.yandex_model_uri,
                ),
                gigachat=GigaChatProviderSettings(
                    scope=settings.gigachat_scope,
                    model=settings.gigachat_model,
                ),
                deepseek=DeepSeekProviderSettings(
                    model=settings.deepseek_model,
                    thinking_enabled=settings.deepseek_thinking_enabled,
                ),
                transport=self._transport,
            )
            models[provider] = factory.create(provider)

        if not models:
            raise RuntimeError(
                "No AI model is configured. Select a cloud provider or configure a local model."
            )

        availability = BackendAvailability(
            cloud=cloud_available,
            local=self._local_model is not None,
        )
        return AssistantRuntime(
            assistant=RunAssistantTurn(
                models=models,
                registry=self._registry,
                dispatcher=self._dispatcher,
            ),
            selected_provider=provider,
            availability=availability,
        )



def build_windows_assistant_runtime(
    *,
    registry: ToolRegistry,
    dispatcher: ToolCallDispatcher,
    local_model: AIModelPort | None = None,
) -> AssistantRuntime:
    """Compose the runtime with per-user JSON preferences and Windows Credential Manager."""
    from awavesq.application.agent.cloud_credentials import CloudProviderCredentials
    from awavesq.infrastructure.provider_preferences_json import (
        JsonCloudProviderPreferencesStore,
    )
    from awavesq.infrastructure.windows_credentials import WindowsCredentialStore

    return AssistantRuntimeFactory(
        preferences=JsonCloudProviderPreferencesStore(),
        credentials=CloudProviderCredentials(WindowsCredentialStore()),
        registry=registry,
        dispatcher=dispatcher,
        local_model=local_model,
    ).build()
