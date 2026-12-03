from __future__ import annotations

import asyncio
from collections.abc import Mapping
from types import MappingProxyType

import pytest

from awavesq.application.agent.policy import AgentMode
from awavesq.application.agent.tool_executor import (
    ToolAuditEvent,
    ToolExecutionStatus,
    ToolExecutor,
    model_safe_tool_result,
)
from awavesq.application.agent.tool_registry import (
    ApplicationTool,
    ToolRegistry,
    validate_tool_arguments,
)
from awavesq.application.ports.ai_model import ModelBackend, ModelToolCall


class RecordingAudit:
    def __init__(self) -> None:
        self.events: list[ToolAuditEvent] = []

    async def append(self, event: ToolAuditEvent) -> None:
        self.events.append(event)


async def _approval_current(_: Mapping[str, object]) -> bool:
    return True


def _schema() -> Mapping[str, object]:
    return {
        "type": "object",
        "properties": {
            "channel_id": {"type": "string", "minLength": 1, "maxLength": 32},
            "gain_db": {"type": "number", "minimum": -12, "maximum": 12},
        },
        "required": ["channel_id", "gain_db"],
        "additionalProperties": False,
    }


def test_schema_validation_rejects_unknown_missing_and_out_of_range_values() -> None:
    schema = _schema()
    validate_tool_arguments(schema, {"channel_id": "front_left", "gain_db": -3.0})
    with pytest.raises(ValueError, match="Unknown tool argument"):
        validate_tool_arguments(
            schema, {"channel_id": "front_left", "gain_db": 0.0, "shell": "rm"}
        )
    with pytest.raises(ValueError, match="Missing required"):
        validate_tool_arguments(schema, {"channel_id": "front_left"})
    with pytest.raises(ValueError, match="exceeds its maximum"):
        validate_tool_arguments(schema, {"channel_id": "front_left", "gain_db": 24})
    with pytest.raises(ValueError, match="must be finite"):
        validate_tool_arguments(schema, {"channel_id": "front_left", "gain_db": float("nan")})


def test_registry_rejects_duplicate_and_untrusted_tool_names() -> None:
    async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
        return {"ok": True}

    registry = ToolRegistry()
    tool = ApplicationTool("read_project", "Read project summary", {
        "type": "object", "properties": {}, "additionalProperties": False,
    }, False, handler)
    registry.register(tool)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(tool)
    with pytest.raises(ValueError, match="Tool name"):
        ApplicationTool("../shell", "Bad", {
            "type": "object", "properties": {}, "additionalProperties": False,
        }, False, handler)
    assert registry.model_tools(backend=ModelBackend.LOCAL, mode=AgentMode.OBSERVER)[0].requires_confirmation is False
    with pytest.raises(ValueError, match="object at its root"):
        ApplicationTool("bad_schema", "Bad schema", {"type": "string"}, False, handler)


def test_read_only_tool_executes_without_confirmation_and_is_audited() -> None:
    async def scenario() -> None:
        invoked: list[bool] = []

        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            invoked.append(True)
            return {"project_name": "demo"}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "read_project", "Read project summary",
            {"type": "object", "properties": {}, "additionalProperties": False},
            False, handler,
        ))
        audit = RecordingAudit()
        executor = ToolExecutor(registry, audit)
        result = await executor.execute(ModelToolCall("c1", "read_project", {}))
        assert result.status is ToolExecutionStatus.COMPLETED
        assert result.output == {"project_name": "demo"}
        assert invoked == [True]
        assert [event.event_type for event in audit.events] == [
            "tool_requested", "tool_execution_started", "tool_completed"
        ]
        assert len(audit.events[0].arguments_sha256) == 64

    asyncio.run(scenario())


def test_mutating_tool_never_runs_before_explicit_confirmation() -> None:
    async def scenario() -> None:
        invoked: list[Mapping[str, object]] = []

        async def handler(args: Mapping[str, object]) -> Mapping[str, object]:
            invoked.append(args)
            return {"updated": True}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "update_profile", "Update DSP profile",
            _schema(), True, handler, _approval_current,
        ))
        audit = RecordingAudit()
        executor = ToolExecutor(registry, audit)
        call = ModelToolCall(
            "c2", "update_profile", {"channel_id": "front_left", "gain_db": -2.0}
        )
        pending = await executor.execute(call, mode=AgentMode.EXECUTOR)
        assert pending.status is ToolExecutionStatus.CONFIRMATION_REQUIRED
        assert pending.confirmation_id is not None
        assert invoked == []
        with pytest.raises(KeyError, match="unknown"):
            await executor.resolve_confirmation("invalid-token", approved=True)
        completed = await executor.resolve_confirmation(
            pending.confirmation_id, approved=True, mode=AgentMode.EXECUTOR
        )
        assert completed.status is ToolExecutionStatus.COMPLETED
        assert len(invoked) == 1
        assert "tool_approved" in [event.event_type for event in audit.events]
        with pytest.raises(KeyError, match="already used"):
            await executor.resolve_confirmation(pending.confirmation_id, approved=True)

    asyncio.run(scenario())


def test_declined_mutation_is_single_use_and_never_invoked() -> None:
    async def scenario() -> None:
        invoked = False

        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            nonlocal invoked
            invoked = True
            return {}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "delete_measurement", "Delete a measurement",
            {"type": "object", "properties": {}, "additionalProperties": False},
            True, handler, _approval_current,
        ))
        audit = RecordingAudit()
        executor = ToolExecutor(registry, audit)
        pending = await executor.execute(ModelToolCall("c3", "delete_measurement", {}), mode=AgentMode.EXECUTOR)
        assert pending.confirmation_id is not None
        rejected = await executor.resolve_confirmation(
            pending.confirmation_id, approved=False, mode=AgentMode.EXECUTOR
        )
        assert rejected.status is ToolExecutionStatus.REJECTED
        assert invoked is False
        assert audit.events[-1].event_type == "tool_rejected"

    asyncio.run(scenario())


def test_unknown_tool_is_rejected_before_handler_execution() -> None:
    async def scenario() -> None:
        executor = ToolExecutor(ToolRegistry(), RecordingAudit())
        with pytest.raises(KeyError, match="not allowlisted"):
            await executor.execute(ModelToolCall("c4", "run_shell", {}))

    asyncio.run(scenario())


def test_registered_schema_is_deeply_detached_and_immutable() -> None:
    async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
        return {"ok": True}

    source_schema = {
        "type": "object",
        "properties": {
            "gain_db": {"type": "number", "minimum": -6, "maximum": 6},
            "mode": {"type": "string", "enum": ["safe", "review"]},
        },
        "required": ["gain_db"],
        "additionalProperties": False,
    }
    tool = ApplicationTool(
        "set_gain", "Set a bounded gain", source_schema, True, handler, _approval_current
    )
    registry = ToolRegistry()
    registry.register(tool)

    # Mutating the caller's original nested dictionaries/lists cannot widen
    # the allowlist after registration.
    source_schema["properties"]["gain_db"]["maximum"] = 1000
    source_schema["properties"]["mode"]["enum"].append("unsafe")
    source_schema["required"].append("mode")

    validate_tool_arguments(tool.input_schema, {"gain_db": 6})
    with pytest.raises(ValueError, match="exceeds its maximum"):
        validate_tool_arguments(tool.input_schema, {"gain_db": 7})
    with pytest.raises(ValueError, match="allowed option"):
        validate_tool_arguments(
            tool.input_schema, {"gain_db": 0, "mode": "unsafe"}
        )

    # The provider-facing schema is a detached JSON-compatible copy. Mutating
    # it cannot affect the trusted validation schema used by the executor.
    provider_schema = registry.model_tools(backend=ModelBackend.LOCAL, mode=AgentMode.EXECUTOR)[0].input_schema
    provider_schema["properties"]["gain_db"]["maximum"] = 5000
    with pytest.raises(ValueError, match="exceeds its maximum"):
        validate_tool_arguments(tool.input_schema, {"gain_db": 7})
    with pytest.raises(TypeError):
        tool.input_schema["properties"]["gain_db"]["maximum"] = 5000


def test_tool_schema_rejects_unimplemented_json_schema_keywords() -> None:
    async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
        return {}

    with pytest.raises(ValueError, match="Unsupported schema keyword"):
        ApplicationTool(
            "read_data",
            "Read data",
            {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
                "patternProperties": {".*": {"type": "string"}},
            },
            False,
            handler,
        )

    with pytest.raises(ValueError, match="explicitly set additionalProperties"):
        ApplicationTool(
            "read_data",
            "Read data",
            {"type": "object", "properties": {}},
            False,
            handler,
        )


class FailingAudit(RecordingAudit):
    def __init__(self, fail_on: str) -> None:
        super().__init__()
        self.fail_on = fail_on

    async def append(self, event: ToolAuditEvent) -> None:
        if event.event_type == self.fail_on:
            raise OSError("simulated audit storage failure")
        await super().append(event)


def test_audit_start_failure_prevents_tool_handler_execution() -> None:
    async def scenario() -> None:
        invoked = False

        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            nonlocal invoked
            invoked = True
            return {"ok": True}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "read_project", "Read project summary",
            {"type": "object", "properties": {}, "additionalProperties": False},
            False, handler,
        ))
        executor = ToolExecutor(registry, FailingAudit("tool_execution_started"))
        with pytest.raises(OSError, match="simulated audit storage failure"):
            await executor.execute(ModelToolCall("audit-start", "read_project", {}))
        assert invoked is False

    asyncio.run(scenario())


def test_completed_tool_is_not_misreported_as_failed_if_completion_audit_fails() -> None:
    async def scenario() -> None:
        invoked = 0

        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            nonlocal invoked
            invoked += 1
            return {"updated": True}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "update_profile", "Update DSP profile",
            {"type": "object", "properties": {}, "additionalProperties": False},
            True, handler, _approval_current,
        ))
        executor = ToolExecutor(registry, FailingAudit("tool_completed"))
        pending = await executor.execute(
            ModelToolCall("audit-complete", "update_profile", {}), mode=AgentMode.EXECUTOR
        )
        assert pending.confirmation_id is not None
        result = await executor.resolve_confirmation(
            pending.confirmation_id, approved=True, mode=AgentMode.EXECUTOR
        )
        assert result.status is ToolExecutionStatus.COMPLETED_AUDIT_FAILED
        assert result.error_code == "audit_persistence_failed_after_execution"
        assert result.output == {"updated": True}
        assert invoked == 1

    asyncio.run(scenario())


def test_handler_failure_and_audit_failure_are_reported_as_ambiguous() -> None:
    async def scenario() -> None:
        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            raise RuntimeError("handler failed")

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "write_project", "Write project",
            {"type": "object", "properties": {}, "additionalProperties": False},
            True, handler, _approval_current,
        ))
        executor = ToolExecutor(registry, FailingAudit("tool_failed"))
        pending = await executor.execute(
            ModelToolCall("audit-fail", "write_project", {}), mode=AgentMode.EXECUTOR
        )
        assert pending.confirmation_id is not None
        result = await executor.resolve_confirmation(
            pending.confirmation_id, approved=True, mode=AgentMode.EXECUTOR
        )
        assert result.status is ToolExecutionStatus.FAILED_AUDIT_FAILED
        assert result.error_code == "handler_failed_audit_unavailable"

    asyncio.run(scenario())


def test_tool_arguments_are_snapshotted_before_audit_await() -> None:
    async def scenario() -> None:
        source_arguments = {"channel_id": "front_left", "gain_db": -2.0}
        observed: list[Mapping[str, object]] = []

        class MutatingAudit(RecordingAudit):
            async def append(self, event: ToolAuditEvent) -> None:
                await super().append(event)
                if event.event_type == "tool_requested":
                    source_arguments["gain_db"] = 99.0

        async def handler(args: Mapping[str, object]) -> Mapping[str, object]:
            observed.append(dict(args))
            return {"applied_gain_db": args["gain_db"]}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "inspect_gain", "Inspect gain arguments", _schema(), False, handler
        ))
        executor = ToolExecutor(registry, MutatingAudit())
        result = await executor.execute(
            ModelToolCall("snapshot", "inspect_gain", source_arguments)
        )
        assert result.status is ToolExecutionStatus.COMPLETED
        assert observed == [{"channel_id": "front_left", "gain_db": -2.0}]
        assert source_arguments["gain_db"] == 99.0

    asyncio.run(scenario())


def test_mapping_proxy_arguments_are_supported_and_detached() -> None:
    async def scenario() -> None:
        observed: list[Mapping[str, object]] = []

        async def handler(args: Mapping[str, object]) -> Mapping[str, object]:
            observed.append(args)
            return {"ok": True}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "read_project", "Read project summary",
            {"type": "object", "properties": {
                "project": {"type": "object", "properties": {
                    "name": {"type": "string"}
                }, "required": ["name"], "additionalProperties": False}
            }, "required": ["project"], "additionalProperties": False},
            False, handler,
        ))
        executor = ToolExecutor(registry, RecordingAudit())
        result = await executor.execute(ModelToolCall(
            "proxy", "read_project",
            MappingProxyType({"project": MappingProxyType({"name": "demo"})}),
        ))
        assert result.status is ToolExecutionStatus.COMPLETED
        assert observed[0] == {"project": {"name": "demo"}}

    asyncio.run(scenario())


def test_confirmation_audit_failure_does_not_leave_an_orphaned_pending_action() -> None:
    async def scenario() -> None:
        invoked = False

        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            nonlocal invoked
            invoked = True
            return {"ok": True}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "update_profile", "Update DSP profile",
            {"type": "object", "properties": {}, "additionalProperties": False},
            True, handler, _approval_current,
        ))
        executor = ToolExecutor(registry, FailingAudit("confirmation_requested"))
        with pytest.raises(OSError, match="simulated audit storage failure"):
            await executor.execute(
                ModelToolCall("orphan", "update_profile", {}), mode=AgentMode.EXECUTOR
            )
        assert executor._pending == {}
        assert invoked is False

    asyncio.run(scenario())


def test_tool_argument_validation_bounds_numeric_and_recursive_complexity() -> None:
    with pytest.raises(ValueError, match="must be finite"):
        validate_tool_arguments(
            _schema(),
            {"channel_id": "front_left", "gain_db": 10**10_000},
        )

    recursive_schema: dict[str, object] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    recursive_schema["properties"] = {"self": recursive_schema}
    recursive_value: dict[str, object] = {}
    recursive_value["self"] = recursive_value
    with pytest.raises(ValueError, match="nesting exceeds"):
        validate_tool_arguments(recursive_schema, recursive_value)

    array_schema = {
        "type": "object",
        "properties": {"values": {
            "type": "array", "items": {"type": "integer"}
        }},
        "additionalProperties": False,
    }
    with pytest.raises(ValueError, match="collection size limit"):
        validate_tool_arguments(array_schema, {"values": list(range(1_025))})


def test_expired_confirmation_is_rejected_without_running_the_handler() -> None:
    async def scenario() -> None:
        invoked = False

        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            nonlocal invoked
            invoked = True
            return {"updated": True}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "update_profile", "Update DSP profile",
            {"type": "object", "properties": {}, "additionalProperties": False},
            True, handler, _approval_current,
        ))
        audit = RecordingAudit()
        executor = ToolExecutor(
            registry, audit, confirmation_ttl_seconds=0.01
        )
        pending = await executor.execute(
            ModelToolCall("expires", "update_profile", {}), mode=AgentMode.EXECUTOR
        )
        assert pending.confirmation_id is not None
        await asyncio.sleep(0.03)
        result = await executor.resolve_confirmation(
            pending.confirmation_id, approved=True, mode=AgentMode.EXECUTOR
        )
        assert result.status is ToolExecutionStatus.REJECTED
        assert result.error_code == "confirmation_expired"
        assert invoked is False
        assert audit.events[-1].event_type == "confirmation_expired"

    asyncio.run(scenario())


def test_stale_project_state_rejects_approved_mutation() -> None:
    async def scenario() -> None:
        invoked = False

        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            nonlocal invoked
            invoked = True
            return {"updated": True}

        async def stale_check(_: Mapping[str, object]) -> bool:
            return False

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "update_profile", "Update DSP profile",
            {"type": "object", "properties": {}, "additionalProperties": False},
            True, handler, stale_check,
        ))
        audit = RecordingAudit()
        executor = ToolExecutor(registry, audit)
        pending = await executor.execute(
            ModelToolCall("stale", "update_profile", {}), mode=AgentMode.EXECUTOR
        )
        assert pending.confirmation_id is not None
        result = await executor.resolve_confirmation(
            pending.confirmation_id, approved=True, mode=AgentMode.EXECUTOR
        )
        assert result.status is ToolExecutionStatus.REJECTED
        assert result.error_code == "stale_project_state"
        assert invoked is False
        assert audit.events[-1].details == "approval_precondition_failed"

    asyncio.run(scenario())


def test_mutating_tool_registration_requires_a_state_revalidation_guard() -> None:
    async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
        return {"ok": True}

    with pytest.raises(ValueError, match="approval_check"):
        ApplicationTool(
            "write_profile",
            "Write DSP profile",
            {"type": "object", "properties": {}, "additionalProperties": False},
            True,
            handler,
        )


def test_approval_check_cannot_mutate_the_approved_handler_arguments() -> None:
    async def scenario() -> None:
        handler_arguments: list[Mapping[str, object]] = []

        async def handler(args: Mapping[str, object]) -> Mapping[str, object]:
            handler_arguments.append(dict(args))
            return {"ok": True}

        async def approval_check(args: Mapping[str, object]) -> bool:
            assert isinstance(args, dict)
            args["gain_db"] = 12.0
            return True

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "update_gain",
            "Update gain",
            {
                "type": "object",
                "properties": {"gain_db": {
                    "type": "number", "minimum": -12, "maximum": 12
                }},
                "required": ["gain_db"],
                "additionalProperties": False,
            },
            True,
            handler,
            approval_check,
        ))
        executor = ToolExecutor(registry, RecordingAudit())
        pending = await executor.execute(
            ModelToolCall("guard-copy", "update_gain", {"gain_db": -3.0}), mode=AgentMode.EXECUTOR
        )
        assert pending.confirmation_id is not None
        result = await executor.resolve_confirmation(
            pending.confirmation_id, approved=True, mode=AgentMode.EXECUTOR
        )
        assert result.status is ToolExecutionStatus.COMPLETED
        assert handler_arguments == [{"gain_db": -3.0}]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "tool_output",
    [
        {"value": float("nan")},
        {"values": list(range(1_025))},
        {"text": "x" * 65_537},
    ],
)
def test_non_json_or_oversized_tool_output_is_rejected(
    tool_output: Mapping[str, object],
) -> None:
    async def scenario() -> None:
        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            return tool_output

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "read_data",
            "Read structured data",
            {"type": "object", "properties": {}, "additionalProperties": False},
            False,
            handler,
        ))
        audit = RecordingAudit()
        executor = ToolExecutor(registry, audit)
        result = await executor.execute(
            ModelToolCall("bad-output", "read_data", {})
        )
        assert result.status is ToolExecutionStatus.COMPLETED_OUTPUT_INVALID
        assert result.error_code == "ValueError"
        assert audit.events[-1].event_type == "tool_completed_output_invalid"

    asyncio.run(scenario())


def test_model_safe_tool_result_never_exposes_confirmation_id() -> None:
    async def scenario() -> None:
        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            return {"updated": True}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "update_profile",
            "Update DSP profile",
            {"type": "object", "properties": {}, "additionalProperties": False},
            True,
            handler,
            _approval_current,
        ))
        executor = ToolExecutor(registry, RecordingAudit())
        pending = await executor.execute(
            ModelToolCall("approval-token", "update_profile", {}), mode=AgentMode.EXECUTOR
        )
        assert pending.confirmation_id is not None
        payload = model_safe_tool_result(pending)
        assert payload["status"] == "confirmation_required"
        assert "confirmation_id" not in payload
        assert pending.confirmation_id not in str(payload)

    asyncio.run(scenario())


def test_approval_check_exception_fails_closed() -> None:
    async def scenario() -> None:
        invoked = False

        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            nonlocal invoked
            invoked = True
            return {"updated": True}

        async def broken_check(_: Mapping[str, object]) -> bool:
            raise RuntimeError("project snapshot unavailable")

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "update_profile",
            "Update DSP profile",
            {"type": "object", "properties": {}, "additionalProperties": False},
            True,
            handler,
            broken_check,
        ))
        audit = RecordingAudit()
        executor = ToolExecutor(registry, audit)
        pending = await executor.execute(
            ModelToolCall("guard-error", "update_profile", {}), mode=AgentMode.EXECUTOR
        )
        assert pending.confirmation_id is not None
        result = await executor.resolve_confirmation(
            pending.confirmation_id, approved=True, mode=AgentMode.EXECUTOR
        )
        assert result.status is ToolExecutionStatus.FAILED
        assert result.error_code == "approval_check_failed"
        assert invoked is False
        assert audit.events[-1].event_type == "approval_check_failed"

    asyncio.run(scenario())
