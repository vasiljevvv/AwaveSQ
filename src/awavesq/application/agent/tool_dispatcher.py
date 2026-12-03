"""Bounded dispatcher for structured model tool calls."""
from __future__ import annotations

from awavesq.application.agent.policy import AgentMode
from awavesq.application.agent.tool_executor import (
    ToolExecutionResult,
    ToolExecutionStatus,
    ToolExecutor,
)
from awavesq.application.ports.ai_model import ModelBackend, ModelResponse, ModelToolCall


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

    async def dispatch(
        self,
        response: ModelResponse,
        *,
        mode: AgentMode = AgentMode.OBSERVER,
    ) -> tuple[ToolExecutionResult, ...]:
        if not isinstance(mode, AgentMode):
            raise TypeError("mode must be an AgentMode.")
        if not isinstance(response, ModelResponse):
            raise TypeError("response must be a ModelResponse.")
        if not isinstance(response.backend, ModelBackend):
            raise TypeError("response.backend must be a ModelBackend.")
        calls = response.tool_calls
        if not isinstance(calls, tuple):
            raise TypeError("response.tool_calls must be a tuple.")
        if len(calls) > self._max_calls:
            raise ValueError("Model response exceeds the per-turn tool-call limit.")
        if any(not isinstance(call, ModelToolCall) for call in calls):
            raise TypeError("Every tool call must be a ModelToolCall.")
        call_ids = [call.call_id for call in calls]
        if any(
            not isinstance(call_id, str) or not call_id.strip() or len(call_id) > 128
            for call_id in call_ids
        ):
            raise ValueError("Every model tool call must have a 1..128 character call ID.")
        if any(
            not isinstance(call.name, str) or not call.name or len(call.name) > 64
            for call in calls
        ):
            raise ValueError("Every model tool call must have a 1..64 character name.")
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("Model response contains duplicate tool-call IDs.")

        results: list[ToolExecutionResult] = []
        for call in calls:
            try:
                result = await self._executor.execute(
                    call, backend=response.backend, mode=mode
                )
            except PermissionError as exc:
                reason = str(exc)
                await self._executor.record_rejection(call, reason)
                result = ToolExecutionResult(
                    call_id=call.call_id,
                    tool_name=call.name,
                    status=ToolExecutionStatus.REJECTED,
                    error_code=reason,
                )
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
