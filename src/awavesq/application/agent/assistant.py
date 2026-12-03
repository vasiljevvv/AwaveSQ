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
        models: Mapping[ModelBackend, AIModelPort],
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
        response_token_limit: int = 2_000,
    ) -> AssistantTurnResult:
        if not isinstance(mode, AgentMode):
            raise TypeError("mode must be an AgentMode selected by the user.")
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
        model = self._models.get(backend)
        if model is None:
            raise RuntimeError(f"The selected {backend.value} model adapter is not configured.")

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
            response=response,
            tool_results=tool_results,
        )
