"""Safe execution boundary for AI-requested application tools."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from time import monotonic
from typing import Protocol
from uuid import uuid4

from awavesq.application.agent.policy import AgentMode, ToolAccess, mode_allows
from awavesq.application.agent.tool_registry import (
    ApplicationTool,
    ToolRegistry,
    validate_tool_arguments,
)
from awavesq.application.ports.ai_model import ModelBackend, ModelToolCall


class ToolExecutionStatus(StrEnum):
    COMPLETED = "completed"
    CONFIRMATION_REQUIRED = "confirmation_required"
    REJECTED = "rejected"
    FAILED = "failed"
    COMPLETED_AUDIT_FAILED = "completed_audit_failed"
    FAILED_AUDIT_FAILED = "failed_audit_failed"
    COMPLETED_OUTPUT_INVALID = "completed_output_invalid"


@dataclass(frozen=True, slots=True)
class ToolAuditEvent:
    event_type: str
    tool_name: str
    call_id: str
    arguments_sha256: str
    occurred_at: datetime
    details: str = ""


class ToolAuditSink(Protocol):
    async def append(self, event: ToolAuditEvent) -> None:
        """Persist an audit event without storing raw potentially sensitive args."""
        ...


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    call_id: str
    tool_name: str
    status: ToolExecutionStatus
    output: Mapping[str, object] | None = None
    confirmation_id: str | None = None
    error_code: str | None = None


@dataclass(frozen=True, slots=True)
class _PendingExecution:
    tool: ApplicationTool
    call: ModelToolCall
    arguments_digest: str
    expires_at_monotonic: float
    mode: AgentMode


class ToolExecutor:
    """Validates and executes tools; mutating operations require explicit approval.

    Pending approvals are single-use, process-local capabilities. They are not
    accepted from the model and are intended to be held by the UI/application.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        audit_sink: ToolAuditSink,
        *,
        confirmation_ttl_seconds: float = 300.0,
    ) -> None:
        if isinstance(confirmation_ttl_seconds, bool) or not isinstance(
            confirmation_ttl_seconds, (int, float)
        ):
            raise ValueError("confirmation_ttl_seconds must be numeric.")
        try:
            ttl = float(confirmation_ttl_seconds)
        except (OverflowError, ValueError) as exc:
            raise ValueError("confirmation_ttl_seconds must be finite.") from exc
        if not math.isfinite(ttl) or not 0 < ttl <= 3_600:
            raise ValueError("confirmation_ttl_seconds must be finite and in 0..3600.")
        self._registry = registry
        self._audit_sink = audit_sink
        self._confirmation_ttl_seconds = ttl
        self._pending: dict[str, _PendingExecution] = {}

    async def execute(
        self,
        call: ModelToolCall,
        *,
        backend: ModelBackend | None = None,
        mode: AgentMode = AgentMode.OBSERVER,
    ) -> ToolExecutionResult:
        if not isinstance(mode, AgentMode):
            raise TypeError("mode must be an AgentMode.")
        if backend is not None and not isinstance(backend, ModelBackend):
            raise TypeError("backend must be a ModelBackend or None.")
        tool = self._registry.get(call.name)
        if not mode_allows(mode, tool.access):
            required_mode = {
                ToolAccess.PROPOSE: AgentMode.ADVISOR.value,
                ToolAccess.DEVICE_WRITE: AgentMode.EXECUTOR.value,
            }[tool.access]
            reason = f"agent_mode_required:{required_mode}"
            await self.record_rejection(call, reason)
            raise PermissionError(reason)
        if tool.local_only and backend is not ModelBackend.LOCAL:
            await self.record_rejection(call, "local_backend_required")
            raise PermissionError("local_backend_required")
        validate_tool_arguments(tool.input_schema, call.arguments)
        # Snapshot before the first await: model-owned mappings may otherwise
        # be mutated while audit persistence is in progress (TOCTOU).
        arguments = _json_compatible(call.arguments)
        if not isinstance(arguments, dict):
            raise TypeError("Tool arguments must be a JSON object.")
        safe_call = ModelToolCall(call.call_id, call.name, arguments)
        digest = _digest_arguments(arguments)
        await self._audit(
            "tool_requested", tool.name, safe_call.call_id, digest, "validated"
        )
        if tool.mutating:
            confirmation_id = uuid4().hex
            await self._audit(
                "confirmation_requested",
                tool.name,
                safe_call.call_id,
                digest,
                "awaiting_user",
            )
            self._pending[confirmation_id] = _PendingExecution(
                tool,
                safe_call,
                digest,
                monotonic() + self._confirmation_ttl_seconds,
                mode,
            )
            return ToolExecutionResult(
                call_id=call.call_id,
                tool_name=tool.name,
                status=ToolExecutionStatus.CONFIRMATION_REQUIRED,
                confirmation_id=confirmation_id,
            )
        return await self._run(tool, safe_call, digest)

    async def record_rejection(self, call: ModelToolCall, reason: str) -> None:
        """Audit a rejected untrusted model call without storing its raw arguments."""
        digest = _safe_digest_arguments(call.arguments)
        await self._audit(
            "tool_rejected", call.name, call.call_id, digest, reason
        )

    async def resolve_confirmation(
        self,
        confirmation_id: str,
        *,
        approved: bool,
        mode: AgentMode = AgentMode.OBSERVER,
    ) -> ToolExecutionResult:
        if not isinstance(mode, AgentMode):
            raise TypeError("mode must be an AgentMode.")
        if not isinstance(approved, bool):
            raise TypeError("approved must be boolean.")
        if (
            not isinstance(confirmation_id, str)
            or len(confirmation_id) != 32
            or any(character not in "0123456789abcdef" for character in confirmation_id)
        ):
            raise KeyError("Confirmation is unknown, expired, or already used.")
        pending = self._pending.pop(confirmation_id, None)
        if pending is None:
            raise KeyError("Confirmation is unknown, expired, or already used.")
        if pending.mode is not AgentMode.EXECUTOR or mode is not AgentMode.EXECUTOR:
            await self._audit(
                "tool_rejected",
                pending.tool.name,
                pending.call.call_id,
                pending.arguments_digest,
                "executor_mode_not_active",
            )
            return ToolExecutionResult(
                call_id=pending.call.call_id,
                tool_name=pending.tool.name,
                status=ToolExecutionStatus.REJECTED,
                error_code="agent_mode_changed",
            )
        if monotonic() >= pending.expires_at_monotonic:
            await self._audit(
                "confirmation_expired",
                pending.tool.name,
                pending.call.call_id,
                pending.arguments_digest,
                "approval_window_elapsed",
            )
            return ToolExecutionResult(
                call_id=pending.call.call_id,
                tool_name=pending.tool.name,
                status=ToolExecutionStatus.REJECTED,
                error_code="confirmation_expired",
            )
        if not approved:
            await self._audit(
                "tool_rejected",
                pending.tool.name,
                pending.call.call_id,
                pending.arguments_digest,
                "user_declined",
            )
            return ToolExecutionResult(
                call_id=pending.call.call_id,
                tool_name=pending.tool.name,
                status=ToolExecutionStatus.REJECTED,
            )
        await self._audit(
            "tool_approved",
            pending.tool.name,
            pending.call.call_id,
            pending.arguments_digest,
            "user_confirmed",
        )
        approval_check = pending.tool.approval_check
        if approval_check is None:
            raise RuntimeError("Mutating tool is missing its approval_check.")
        try:
            check_arguments = _json_compatible(pending.call.arguments)
            if not isinstance(check_arguments, dict):
                raise TypeError("Approval arguments must be a JSON object.")
            is_current = await approval_check(check_arguments)
            if not isinstance(is_current, bool):
                raise TypeError("approval_check must return bool.")
        except Exception as exc:
            await self._audit(
                "approval_check_failed",
                pending.tool.name,
                pending.call.call_id,
                pending.arguments_digest,
                type(exc).__name__,
            )
            return ToolExecutionResult(
                call_id=pending.call.call_id,
                tool_name=pending.tool.name,
                status=ToolExecutionStatus.FAILED,
                error_code="approval_check_failed",
            )
        if not is_current:
            await self._audit(
                "tool_rejected",
                pending.tool.name,
                pending.call.call_id,
                pending.arguments_digest,
                "approval_precondition_failed",
            )
            return ToolExecutionResult(
                call_id=pending.call.call_id,
                tool_name=pending.tool.name,
                status=ToolExecutionStatus.REJECTED,
                error_code="stale_project_state",
            )
        if monotonic() >= pending.expires_at_monotonic:
            await self._audit(
                "confirmation_expired",
                pending.tool.name,
                pending.call.call_id,
                pending.arguments_digest,
                "approval_check_exceeded_window",
            )
            return ToolExecutionResult(
                call_id=pending.call.call_id,
                tool_name=pending.tool.name,
                status=ToolExecutionStatus.REJECTED,
                error_code="confirmation_expired",
            )
        return await self._run(
            pending.tool, pending.call, pending.arguments_digest
        )

    async def _run(
        self, tool: ApplicationTool, call: ModelToolCall, digest: str
    ) -> ToolExecutionResult:
        # A durable start record is a prerequisite for invoking a handler.
        # If it cannot be written, the operation is not attempted.
        await self._audit(
            "tool_execution_started", tool.name, call.call_id, digest, "started"
        )
        try:
            output = await tool.handler(call.arguments)
        except Exception as exc:
            try:
                await self._audit(
                    "tool_failed",
                    tool.name,
                    call.call_id,
                    digest,
                    type(exc).__name__,
                )
            except Exception:
                return ToolExecutionResult(
                    call_id=call.call_id,
                    tool_name=tool.name,
                    status=ToolExecutionStatus.FAILED_AUDIT_FAILED,
                    error_code="handler_failed_audit_unavailable",
                )
            return ToolExecutionResult(
                call_id=call.call_id,
                tool_name=tool.name,
                status=ToolExecutionStatus.FAILED,
                error_code=type(exc).__name__,
            )

        try:
            if not isinstance(output, Mapping):
                raise TypeError("Tool handler must return a mapping.")
            detached_output = _json_compatible(output)
            if not isinstance(detached_output, dict):
                raise TypeError("Tool handler output must be a JSON object.")
            encoded_output = json.dumps(
                detached_output,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            if len(encoded_output.encode("utf-8")) > 1_000_000:
                raise ValueError("Tool handler output exceeds the 1 MB limit.")
        except Exception as exc:
            try:
                await self._audit(
                    "tool_completed_output_invalid",
                    tool.name,
                    call.call_id,
                    digest,
                    type(exc).__name__,
                )
            except Exception:
                return ToolExecutionResult(
                    call_id=call.call_id,
                    tool_name=tool.name,
                    status=ToolExecutionStatus.COMPLETED_AUDIT_FAILED,
                    error_code="audit_persistence_failed_after_execution",
                )
            return ToolExecutionResult(
                call_id=call.call_id,
                tool_name=tool.name,
                status=ToolExecutionStatus.COMPLETED_OUTPUT_INVALID,
                error_code=type(exc).__name__,
            )

        try:
            await self._audit(
                "tool_completed", tool.name, call.call_id, digest, "success"
            )
        except Exception:
            # The handler has already returned. Never report a plain failure:
            # callers must not blindly retry a possibly completed mutation.
            return ToolExecutionResult(
                call_id=call.call_id,
                tool_name=tool.name,
                status=ToolExecutionStatus.COMPLETED_AUDIT_FAILED,
                output=detached_output,
                error_code="audit_persistence_failed_after_execution",
            )
        return ToolExecutionResult(
            call_id=call.call_id,
            tool_name=tool.name,
            status=ToolExecutionStatus.COMPLETED,
            output=detached_output,
        )

    async def _audit(
        self,
        event_type: str,
        tool_name: str,
        call_id: str,
        digest: str,
        details: str,
    ) -> None:
        await self._audit_sink.append(
            ToolAuditEvent(
                event_type=event_type,
                tool_name=tool_name,
                call_id=call_id,
                arguments_sha256=digest,
                occurred_at=datetime.now(UTC),
                details=details,
            )
        )


def _json_compatible(value: object, depth: int = 0) -> object:
    """Copy supported argument values into detached JSON-compatible objects."""
    if depth > 16:
        raise ValueError("Tool argument nesting exceeds 16 levels.")
    if isinstance(value, Mapping):
        if len(value) > 1_024:
            raise ValueError("Tool argument/output object exceeds the collection size limit.")
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Tool argument object keys must be strings.")
        return {key: _json_compatible(child, depth + 1) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > 1_024:
            raise ValueError("Tool argument/output array exceeds the collection size limit.")
        return [_json_compatible(child, depth + 1) for child in value]
    if isinstance(value, str):
        if len(value) > 65_536:
            raise ValueError("Tool argument/output string exceeds the size limit.")
        return value
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        if value.bit_length() > 4_096:
            raise ValueError("Tool argument/output integer exceeds the numeric size limit.")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Tool argument/output numbers must be finite.")
        return value
    raise TypeError(f"Unsupported tool argument value: {type(value).__name__}.")


def _digest_arguments(arguments: Mapping[str, object]) -> str:
    canonical = json.dumps(
        _json_compatible(arguments),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _safe_digest_arguments(arguments: object) -> str:
    try:
        canonical = json.dumps(
            _json_compatible(arguments),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (RecursionError, TypeError, ValueError):
        canonical = f"<unserializable:{type(arguments).__name__}>"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def model_safe_tool_result(result: ToolExecutionResult) -> dict[str, object]:
    """Build a model-facing result without leaking UI approval capabilities."""
    if not isinstance(result, ToolExecutionResult):
        raise TypeError("result must be a ToolExecutionResult.")
    payload: dict[str, object] = {
        "call_id": result.call_id,
        "tool_name": result.tool_name,
        "status": result.status.value,
    }
    if result.output is not None:
        payload["output"] = _json_compatible(result.output)
    if result.error_code is not None:
        payload["error_code"] = result.error_code
    # confirmation_id is intentionally UI/application-only and never returned.
    return payload
