from __future__ import annotations

import asyncio
from collections.abc import Mapping

import pytest

from awavesq.application.agent.tool_dispatcher import ToolCallDispatcher
from awavesq.application.agent.tool_executor import ToolAuditEvent, ToolExecutor
from awavesq.application.agent.tool_registry import ApplicationTool, ToolRegistry
from awavesq.application.ports.ai_model import ModelBackend, ModelResponse, ModelToolCall


class NullAudit:
    def __init__(self) -> None:
        self.events: list[ToolAuditEvent] = []

    async def append(self, event: ToolAuditEvent) -> None:
        self.events.append(event)


def test_dispatcher_limits_calls_and_rejects_duplicate_ids_before_execution() -> None:
    async def scenario() -> None:
        invoked: list[str] = []

        async def handler(args: Mapping[str, object]) -> Mapping[str, object]:
            invoked.append(str(args["name"]))
            return {"ok": True}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "read_item", "Read an item",
            {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            },
            False, handler,
        ))
        dispatcher = ToolCallDispatcher(ToolExecutor(registry, NullAudit()), max_calls_per_response=4)
        duplicate = ModelResponse(
            ModelBackend.LOCAL,
            "test",
            tool_calls=(
                ModelToolCall("same", "read_item", {"name": "a"}),
                ModelToolCall("same", "read_item", {"name": "b"}),
            ),
        )
        with pytest.raises(ValueError, match="duplicate"):
            await dispatcher.dispatch(duplicate)
        assert invoked == []

        limited_dispatcher = ToolCallDispatcher(
            ToolExecutor(registry, NullAudit()), max_calls_per_response=1
        )
        one = ModelResponse(
            ModelBackend.LOCAL,
            "test",
            tool_calls=(
                ModelToolCall("one", "read_item", {"name": "a"}),
                ModelToolCall("two", "read_item", {"name": "b"}),
            ),
        )
        with pytest.raises(ValueError, match="per-turn"):
            await limited_dispatcher.dispatch(one)
        assert invoked == []

    asyncio.run(scenario())


def test_dispatcher_rejects_unknown_tools_and_invalid_arguments_without_crashing() -> None:
    async def scenario() -> None:
        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            return {"ok": True}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "read_item", "Read an item",
            {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            },
            False, handler,
        ))
        audit = NullAudit()
        dispatcher = ToolCallDispatcher(ToolExecutor(registry, audit))
        response = ModelResponse(
            ModelBackend.CLOUD,
            "test",
            tool_calls=(
                ModelToolCall("unknown", "exec_shell", {}),
                ModelToolCall("invalid", "read_item", {"name": "x", "extra": True}),
            ),
        )
        results = await dispatcher.dispatch(response)
        assert [result.error_code for result in results] == [
            "tool_not_allowlisted", "invalid_tool_arguments"
        ]
        assert [event.details for event in audit.events] == [
            "tool_not_allowlisted", "invalid_tool_arguments"
        ]

    asyncio.run(scenario())


def test_dispatcher_rejects_malformed_tool_call_envelopes() -> None:
    async def scenario() -> None:
        dispatcher = ToolCallDispatcher(ToolExecutor(ToolRegistry(), NullAudit()))
        with pytest.raises(TypeError, match="must be a tuple"):
            await dispatcher.dispatch(ModelResponse(
                ModelBackend.LOCAL, "test",
                tool_calls=[ModelToolCall("c1", "read_item", {})],  # type: ignore[arg-type]
            ))
        with pytest.raises(TypeError, match="ModelToolCall"):
            await dispatcher.dispatch(ModelResponse(
                ModelBackend.LOCAL, "test",
                tool_calls=(object(),),  # type: ignore[arg-type]
            ))
        with pytest.raises(ValueError, match="call ID"):
            await dispatcher.dispatch(ModelResponse(
                ModelBackend.LOCAL, "test",
                tool_calls=(ModelToolCall("x" * 129, "read_item", {}),),
            ))

    asyncio.run(scenario())


def test_rejection_audit_handles_recursive_untrusted_arguments() -> None:
    async def scenario() -> None:
        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            return {"ok": True}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "read_item", "Read an item",
            {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            },
            False, handler,
        ))
        audit = NullAudit()
        dispatcher = ToolCallDispatcher(ToolExecutor(registry, audit))
        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        result = await dispatcher.dispatch(ModelResponse(
            ModelBackend.LOCAL,
            "test",
            tool_calls=(
                ModelToolCall("cyclic", "read_item", {"name": cyclic}),
            ),
        ))
        assert result[0].status.value == "rejected"
        assert audit.events[-1].event_type == "tool_rejected"

    asyncio.run(scenario())


def test_local_only_tool_is_rejected_from_cloud_response() -> None:
    async def scenario() -> None:
        invoked = False

        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            nonlocal invoked
            invoked = True
            return {"private": True}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "read_private_project",
            "Read private project summary",
            {"type": "object", "properties": {}, "additionalProperties": False},
            False,
            handler,
            local_only=True,
        ))
        audit = NullAudit()
        dispatcher = ToolCallDispatcher(ToolExecutor(registry, audit))
        result = await dispatcher.dispatch(ModelResponse(
            ModelBackend.CLOUD,
            "cloud-test",
            tool_calls=(
                ModelToolCall("cloud-private", "read_private_project", {}),
            ),
        ))
        assert result[0].error_code == "local_backend_required"
        assert result[0].status.value == "rejected"
        assert invoked is False
        assert audit.events[-1].details == "local_backend_required"

    asyncio.run(scenario())


def test_local_only_tool_executes_only_for_local_response() -> None:
    async def scenario() -> None:
        invoked = False

        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            nonlocal invoked
            invoked = True
            return {"private": True}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "read_private_project",
            "Read private project summary",
            {"type": "object", "properties": {}, "additionalProperties": False},
            False,
            handler,
            local_only=True,
        ))
        audit = NullAudit()
        dispatcher = ToolCallDispatcher(ToolExecutor(registry, audit))
        result = await dispatcher.dispatch(ModelResponse(
            ModelBackend.LOCAL,
            "local-test",
            tool_calls=(
                ModelToolCall("local-private", "read_private_project", {}),
            ),
        ))
        assert result[0].status.value == "completed"
        assert invoked is True

    asyncio.run(scenario())


def test_dispatcher_rejects_non_enum_backend_identity() -> None:
    async def scenario() -> None:
        dispatcher = ToolCallDispatcher(ToolExecutor(ToolRegistry(), NullAudit()))
        with pytest.raises(TypeError, match="response.backend"):
            await dispatcher.dispatch(ModelResponse(
                "local", "test"  # type: ignore[arg-type]
            ))

    asyncio.run(scenario())
