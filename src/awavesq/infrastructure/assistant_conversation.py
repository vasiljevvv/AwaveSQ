"""Provider-neutral application service for local-first and consented cloud turns."""
from __future__ import annotations

from awavesq.application.agent.assistant import AssistantTurnResult
from awavesq.application.agent.policy import AgentMode
from awavesq.application.agent.system_prompt import AWAVESQ_SYSTEM_PROMPT
from awavesq.application.ports.project_context import ProjectContextPort
from awavesq.application.ports.ai_model import (
    AIModelPort,
    DataSensitivity,
    ModelMessage,
    RoutePreference,
)
from awavesq.infrastructure.assistant_runtime import AssistantRuntimeFactory


class ConfiguredAssistantConversationService:
    """Execute one local turn or one cloud turn with explicit per-turn consent.

    Only the messages supplied by the conversation UI are sent. Project state is
    not appended automatically. Project summary tools are local-only and are
    therefore withheld from cloud models by ToolRegistry.
    """

    def __init__(self, runtime_factory: AssistantRuntimeFactory) -> None:
        self._runtime_factory = runtime_factory

    async def send(
        self,
        messages: tuple[ModelMessage, ...],
        *,
        mode: AgentMode,
        allow_cloud: bool,
    ) -> AssistantTurnResult:
        if not isinstance(allow_cloud, bool):
            raise TypeError("allow_cloud must be a boolean.")
        if not isinstance(mode, AgentMode):
            raise TypeError("mode must be an AgentMode.")
        if not isinstance(messages, tuple) or not messages:
            raise ValueError("messages must be a non-empty tuple.")
        if not all(isinstance(item, ModelMessage) for item in messages):
            raise TypeError("messages must contain only ModelMessage values.")

        runtime = self._runtime_factory.build()
        if allow_cloud:
            if runtime.selected_provider is None or not runtime.availability.cloud:
                raise RuntimeError("selected_cloud_provider_unavailable")
            preference = RoutePreference.CLOUD_PREFERRED
        else:
            if not runtime.availability.local:
                raise RuntimeError("local_model_not_configured")
            preference = RoutePreference.LOCAL_ONLY
        trusted_messages = (
            ModelMessage(role="system", content=AWAVESQ_SYSTEM_PROMPT),
            *(message for message in messages if message.role != "system"),
        )
        return await runtime.execute(
            trusted_messages,
            preference=preference,
            sensitivity=DataSensitivity.STANDARD,
            mode=mode,
        )



def build_windows_assistant_conversation_service(
    project_context: ProjectContextPort,
    *,
    local_model: AIModelPort | None = None,
) -> ConfiguredAssistantConversationService:
    """Compose the cloud conversation service with Windows-only secure storage."""
    from awavesq.application.agent.cloud_credentials import CloudProviderCredentials
    from awavesq.application.agent.project_tools import create_project_summary_tool
    from awavesq.application.agent.tool_dispatcher import ToolCallDispatcher
    from awavesq.application.agent.tool_executor import ToolExecutor
    from awavesq.application.agent.tool_registry import ToolRegistry
    from awavesq.infrastructure.assistant_runtime import AssistantRuntimeFactory
    from awavesq.infrastructure.provider_preferences_json import (
        JsonCloudProviderPreferencesStore,
    )
    from awavesq.infrastructure.sqlite_tool_audit import (
        SQLiteToolAuditSink,
        default_tool_audit_path,
    )
    from awavesq.infrastructure.windows_credentials import WindowsCredentialStore

    registry = ToolRegistry()
    registry.register(create_project_summary_tool(project_context))
    audit_sink = SQLiteToolAuditSink(default_tool_audit_path())
    dispatcher = ToolCallDispatcher(ToolExecutor(registry, audit_sink))
    runtime_factory = AssistantRuntimeFactory(
        preferences=JsonCloudProviderPreferencesStore(),
        credentials=CloudProviderCredentials(WindowsCredentialStore()),
        registry=registry,
        dispatcher=dispatcher,
        local_model=local_model,
    )
    return ConfiguredAssistantConversationService(runtime_factory)
