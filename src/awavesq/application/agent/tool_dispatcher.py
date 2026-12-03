"""Bounded dispatcher for structured model tool calls."""
from __future__ import annotations

from awavesq.application.agent.tool_executor import (
    ToolExecutionResult,
    ToolExecutionStatus,
    ToolExecutor,
)
from awavesq.application.ports.ai_model import ModelResponse


class ToolCallDispatcher:
    """Dispatch one model response without allowing unbounded tool loops."""

    def __init__(self, executor: ToolExecutor, *, max_calls_per_response: int = 4) -> None:
        if isinstance(max_calls_per_response, bool) or not isinstance(
            max_calls_per_response, int
        ):
            raise TypeError("max_calls_per_response must be an integer.")
        if not 1 <= max_calls_per_response <= 16:
            raise ValueError("max_calls_per_response must be in the range 1..16.")
        self._executor = executor
        self._max_calls = max_calls_per_response

    async def dispatch(self, response: ModelResponse) -> tuple[ToolExecutionResult, ...]:
        if not isinstance(response, ModelResponse):
            raise TypeError("response must be a ModelResponse.")
        calls = response.tool_calls
        if len(calls) > self._max_calls:
            raise ValueError("Model response exceeds the per-turn tool-call limit.")
        call_ids = [call.call_id for call in calls]
        if any(not isinstance(call_id, str) or not call_id.strip() for call_id in call_ids):
            raise ValueError("Every model tool call must have a non-empty call ID.")
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("Model response contains duplicate tool-call IDs.")

        results: list[ToolExecutionResult] = []
        for call in calls:
            try:
                result = await self._executor.execute(call)
            except KeyError:
                await self._executor.record_rejection(call, "tool_not_allowlisted")
                result = ToolExecutionResult(
                    call_id=call.call_id,
                    tool_name=call.name,
                    status=ToolExecutionStatus.REJECTED,
                    error_code="tool_not_allowlisted",
                )
            except (TypeError, ValueError):
                await self._executor.record_rejection(call, "invalid_tool_arguments")
                result = ToolExecutionResult(
                    call_id=call.call_id,
                    tool_name=call.name,
                    status=ToolExecutionStatus.REJECTED,
                    error_code="invalid_tool_arguments",
                )
            results.append(result)
        return tuple(results)
