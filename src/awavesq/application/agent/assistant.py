"""Provider-neutral orchestration for one hybrid AI assistant turn."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from awavesq.application.agent.policy import AgentMode
from awavesq.application.agent.tool_dispatcher import ToolCallDispatcher
from awavesq.application.agent.tool_executor import ToolExecutionResult
from awavesq.application.agent.tool_registry import ToolRegistry
from awavesq.application.ports.ai_model import (
    AIModelPort,
    BackendAvailability,
    CloudProvider,
    DataSensitivity,
    ModelBackend,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RoutePreference,
    select_backend,
)


@dataclass(frozen=True, slots=True)
class AssistantTurnResult:
    mode: AgentMode
    backend: ModelBackend
    provider: CloudProvider | None
    response: ModelResponse
    tool_results: tuple[ToolExecutionResult, ...]


class RunAssistantTurn:
    """Run one model turn and dispatch its bounded tool calls.

    This use case deliberately does not auto-loop after tool execution. The
    application/UI receives tool results and any pending approval requests,
    then decides what context to send in a subsequent model turn.
    """

    def __init__(
        self,
        *,
        models: Mapping[ModelBackend | CloudProvider, AIModelPort],
        registry: ToolRegistry,
        dispatcher: ToolCallDispatcher,
    ) -> None:
        self._models = dict(models)
        self._registry = registry
        self._dispatcher = dispatcher

    async def execute(
        self,
        messages: tuple[ModelMessage, ...],
        *,
        preference: RoutePreference,
        sensitivity: DataSensitivity,
        availability: BackendAvailability,
        mode: AgentMode,
        provider: CloudProvider | None = None,
        response_token_limit: int = 2_000,
    ) -> AssistantTurnResult:
        if not isinstance(mode, AgentMode):
            raise TypeError("mode must be an AgentMode selected by the user.")
        if provider is not None and not isinstance(provider, CloudProvider):
            raise TypeError("provider must be a CloudProvider or None.")
        if not isinstance(messages, tuple) or not messages:
            raise ValueError("messages must be a non-empty tuple.")
        if not all(isinstance(message, ModelMessage) for message in messages):
            raise TypeError("messages must contain only ModelMessage values.")
        if (
            isinstance(response_token_limit, bool)
            or not isinstance(response_token_limit, int)
            or not 1 <= response_token_limit <= 16_384
        ):
            raise ValueError("response_token_limit must be an integer in 1..16384.")

        backend = select_backend(preference, sensitivity, availability)
        selected_provider = provider if backend is ModelBackend.CLOUD else None
        if backend is ModelBackend.CLOUD and selected_provider is None:
            raise RuntimeError("No cloud provider has been explicitly selected.")
        if selected_provider is not None:
            model = self._models.get(provider)
            has_provider_adapters = any(
                isinstance(key, CloudProvider) for key in self._models
            )
            if model is None and not has_provider_adapters:
                # Compatibility for integrations that expose one generic cloud model.
                model = self._models.get(ModelBackend.CLOUD)
        else:
            model = self._models.get(ModelBackend.LOCAL)
        if model is None:
            provider_name = selected_provider.value if selected_provider else backend.value
            raise RuntimeError(f"The selected {provider_name} model adapter is not configured.")

        request = ModelRequest(
            messages=messages,
            tools=self._registry.model_tools(backend=backend, mode=mode),
            response_token_limit=response_token_limit,
        )
        response = await model.complete(request)
        if not isinstance(response, ModelResponse):
            raise TypeError("AI model adapter must return ModelResponse.")
        if response.backend is not backend:
            raise RuntimeError("AI model adapter returned a response for the wrong backend.")

        tool_results = await self._dispatcher.dispatch(response, mode=mode)
        return AssistantTurnResult(
            mode=mode,
            backend=backend,
            provider=selected_provider,
            response=response,
            tool_results=tool_results,
        )
