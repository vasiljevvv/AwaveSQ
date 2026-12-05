from __future__ import annotations

import asyncio
from collections.abc import Mapping

from awavesq.application.agent.policy import AgentMode, ToolAccess
from awavesq.application.agent.tool_executor import (
    ToolAuditEvent,
    ToolExecutionStatus,
    ToolExecutor,
)
from awavesq.application.agent.tool_registry import ApplicationTool, ToolRegistry
from awavesq.application.ports.ai_model import ModelBackend, ModelToolCall


class Audit:
    def __init__(self) -> None:
        self.events: list[ToolAuditEvent] = []

    async def append(self, event: ToolAuditEvent) -> None:
        self.events.append(event)


async def _current(_: Mapping[str, object]) -> bool:
    return True


def _tool(
    name: str,
    access: ToolAccess,
    handler,
) -> ApplicationTool:
    return ApplicationTool(
        name=name,
        description=f"{name} test tool",
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        mutating=access is ToolAccess.DEVICE_WRITE,
        handler=handler,
        approval_check=_current if access is ToolAccess.DEVICE_WRITE else None,
        access=access,
    )


def test_mode_capability_matrix_filters_model_tool_schemas() -> None:
    async def scenario() -> None:
        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            return {"ok": True}

        registry = ToolRegistry()
        registry.register(_tool("read_project", ToolAccess.READ, handler))
        registry.register(_tool("propose_filters", ToolAccess.PROPOSE, handler))
        registry.register(_tool("write_processor", ToolAccess.DEVICE_WRITE, handler))

        def names(mode: AgentMode) -> set[str]:
            return {
                item.name
                for item in registry.model_tools(
                    backend=ModelBackend.LOCAL,
                    mode=mode,
                )
            }

        assert names(AgentMode.OBSERVER) == {"read_project"}
        assert names(AgentMode.ADVISOR) == {"read_project", "propose_filters"}
        assert names(AgentMode.EXECUTOR) == {
            "read_project",
            "propose_filters",
            "write_processor",
        }

    asyncio.run(scenario())


def test_observer_and_advisor_cannot_invoke_device_write() -> None:
    async def scenario() -> None:
        invoked = False

        async def write(_: Mapping[str, object]) -> Mapping[str, object]:
            nonlocal invoked
            invoked = True
            return {"written": True}

        registry = ToolRegistry()
        registry.register(_tool("write_processor", ToolAccess.DEVICE_WRITE, write))
        audit = Audit()
        executor = ToolExecutor(registry, audit)
        call = ModelToolCall("write-call", "write_processor", {})

        for mode in (AgentMode.OBSERVER, AgentMode.ADVISOR):
            try:
                await executor.execute(call, backend=ModelBackend.LOCAL, mode=mode)
            except PermissionError as exc:
                assert str(exc) == "agent_mode_required:executor"
            else:
                raise AssertionError(f"{mode.value} unexpectedly invoked a device write")

        assert invoked is False
        assert [event.details for event in audit.events] == [
            "agent_mode_required:executor",
            "agent_mode_required:executor",
        ]

    asyncio.run(scenario())


def test_advisor_can_create_proposal_but_never_apply_it() -> None:
    async def scenario() -> None:
        invoked: list[str] = []

        async def proposal(_: Mapping[str, object]) -> Mapping[str, object]:
            invoked.append("proposal")
            return {"diff": [{"path": "channels.front_left.peq[0].gain_db", "before": 0, "after": -2}]}

        async def apply(_: Mapping[str, object]) -> Mapping[str, object]:
            invoked.append("apply")
            return {"written": True}

        registry = ToolRegistry()
        registry.register(_tool("propose_filters", ToolAccess.PROPOSE, proposal))
        registry.register(_tool("write_processor", ToolAccess.DEVICE_WRITE, apply))
        executor = ToolExecutor(registry, Audit())

        result = await executor.execute(
            ModelToolCall("proposal", "propose_filters", {}),
            backend=ModelBackend.LOCAL,
            mode=AgentMode.ADVISOR,
        )
        assert result.status is ToolExecutionStatus.COMPLETED
        assert result.output is not None
        assert result.output["diff"]
        assert invoked == ["proposal"]

        try:
            await executor.execute(
                ModelToolCall("apply", "write_processor", {}),
                backend=ModelBackend.LOCAL,
                mode=AgentMode.ADVISOR,
            )
        except PermissionError:
            pass
        else:
            raise AssertionError("Advisor unexpectedly applied a DSP change")
        assert invoked == ["proposal"]

    asyncio.run(scenario())


def test_executor_device_write_still_requires_explicit_confirmation() -> None:
    async def scenario() -> None:
        invoked = False

        async def write(_: Mapping[str, object]) -> Mapping[str, object]:
            nonlocal invoked
            invoked = True
            return {"written": True}

        registry = ToolRegistry()
        registry.register(_tool("write_processor", ToolAccess.DEVICE_WRITE, write))
        executor = ToolExecutor(registry, Audit())
        pending = await executor.execute(
            ModelToolCall("write", "write_processor", {}),
            backend=ModelBackend.LOCAL,
            mode=AgentMode.EXECUTOR,
        )
        assert pending.status is ToolExecutionStatus.CONFIRMATION_REQUIRED
        assert pending.confirmation_id is not None
        assert invoked is False

        result = await executor.resolve_confirmation(
            pending.confirmation_id,
            approved=True,
            mode=AgentMode.EXECUTOR,
        )
        assert result.status is ToolExecutionStatus.COMPLETED
        assert invoked is True

    asyncio.run(scenario())


def test_pending_device_write_is_invalidated_if_user_changes_mode() -> None:
    async def scenario() -> None:
        invoked = False

        async def write(_: Mapping[str, object]) -> Mapping[str, object]:
            nonlocal invoked
            invoked = True
            return {"written": True}

        registry = ToolRegistry()
        registry.register(_tool("write_processor", ToolAccess.DEVICE_WRITE, write))
        audit = Audit()
        executor = ToolExecutor(registry, audit)
        pending = await executor.execute(
            ModelToolCall("write", "write_processor", {}),
            backend=ModelBackend.LOCAL,
            mode=AgentMode.EXECUTOR,
        )
        assert pending.confirmation_id is not None

        result = await executor.resolve_confirmation(
            pending.confirmation_id,
            approved=True,
            mode=AgentMode.ADVISOR,
        )
        assert result.status is ToolExecutionStatus.REJECTED
        assert result.error_code == "agent_mode_changed"
        assert invoked is False
        assert audit.events[-1].details == "executor_mode_not_active"

    asyncio.run(scenario())
