"""Provider-neutral application service backed by the configured assistant runtime."""
from __future__ import annotations

from awavesq.application.agent.assistant import AssistantTurnResult
from awavesq.application.agent.policy import AgentMode
from awavesq.application.ports.ai_model import (
    DataSensitivity,
    ModelMessage,
    RoutePreference,
)
from awavesq.infrastructure.assistant_runtime import AssistantRuntimeFactory


class ConfiguredAssistantConversationService:
    """Execute one cloud conversation turn with explicit per-turn consent.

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
        if not allow_cloud:
            raise PermissionError("cloud_consent_required")
        if not isinstance(mode, AgentMode):
            raise TypeError("mode must be an AgentMode.")
        if not isinstance(messages, tuple) or not messages:
            raise ValueError("messages must be a non-empty tuple.")
        if not all(isinstance(item, ModelMessage) for item in messages):
            raise TypeError("messages must contain only ModelMessage values.")

        runtime = self._runtime_factory.build()
        return await runtime.execute(
            messages,
            preference=RoutePreference.CLOUD_PREFERRED,
            sensitivity=DataSensitivity.STANDARD,
            mode=mode,
        )
