from __future__ import annotations

import asyncio
from collections.abc import Mapping

import pytest

from awavesq.application.agent.assistant import RunAssistantTurn
from awavesq.application.agent.policy import AgentMode
from awavesq.application.agent.tool_dispatcher import ToolCallDispatcher
from awavesq.application.agent.tool_executor import ToolAuditEvent, ToolExecutor
from awavesq.application.agent.tool_registry import ApplicationTool, ToolRegistry
from awavesq.application.ports.ai_model import (
    BackendAvailability,
    CloudProvider,
    DataSensitivity,
    ModelBackend,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelToolCall,
    RoutePreference,
)


class RecordingAudit:
    async def append(self, event: ToolAuditEvent) -> None:
        return None


class FakeModel:
    def __init__(self, backend: ModelBackend, response: ModelResponse) -> None:
        self.backend = backend
        self.response = response
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return self.response


def test_assistant_turn_routes_sensitive_context_to_local_and_dispatches_tools() -> None:
    async def scenario() -> None:
        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
            return {"status": "read"}

        registry = ToolRegistry()
        registry.register(ApplicationTool(
            "read_status", "Read current status",
            {"type": "object", "properties": {}, "additionalProperties": False},
            False, handler,
        ))
        local = FakeModel(
            ModelBackend.LOCAL,
            ModelResponse(
                ModelBackend.LOCAL,
                "local-test",
                text="Checking status.",
                tool_calls=(ModelToolCall("call1", "read_status", {}),),
            ),
        )
        cloud = FakeModel(
            ModelBackend.CLOUD,
            ModelResponse(ModelBackend.CLOUD, "cloud-test", text="cloud"),
        )
        dispatcher = ToolCallDispatcher(ToolExecutor(registry, RecordingAudit()))
        use_case = RunAssistantTurn(
            models={ModelBackend.LOCAL: local, ModelBackend.CLOUD: cloud},
            registry=registry,
            dispatcher=dispatcher,
        )
        result = await use_case.execute(
            (ModelMessage("user", "Check my project status."),),
            preference=RoutePreference.CLOUD_PREFERRED,
            sensitivity=DataSensitivity.SENSITIVE,
            availability=BackendAvailability(cloud=True, local=True),
            mode=AgentMode.OBSERVER,
        )
        assert result.backend is ModelBackend.LOCAL
        assert len(local.requests) == 1
        assert cloud.requests == []
        assert local.requests[0].tools[0].name == "read_status"
        assert result.tool_results[0].output == {"status": "read"}

    asyncio.run(scenario())


def test_assistant_turn_fails_closed_when_local_adapter_missing() -> None:
    async def scenario() -> None:
        registry = ToolRegistry()
        cloud = FakeModel(
            ModelBackend.CLOUD,
            ModelResponse(ModelBackend.CLOUD, "cloud-test"),
        )
        use_case = RunAssistantTurn(
            models={ModelBackend.CLOUD: cloud},
            registry=registry,
            dispatcher=ToolCallDispatcher(
                ToolExecutor(registry, RecordingAudit())
            ),
        )
        with pytest.raises(RuntimeError, match="local model adapter is not configured"):
            await use_case.execute(
                (ModelMessage("user", "Analyze my measurement."),),
                preference=RoutePreference.AUTO,
                sensitivity=DataSensitivity.SENSITIVE,
                availability=BackendAvailability(cloud=True, local=True),
            mode=AgentMode.OBSERVER,
            )
        assert cloud.requests == []

    asyncio.run(scenario())


def test_assistant_turn_rejects_adapter_backend_mismatch() -> None:
    async def scenario() -> None:
        registry = ToolRegistry()
        local = FakeModel(
            ModelBackend.LOCAL,
            ModelResponse(ModelBackend.CLOUD, "wrong-backend"),
        )
        use_case = RunAssistantTurn(
            models={ModelBackend.LOCAL: local},
            registry=registry,
            dispatcher=ToolCallDispatcher(
                ToolExecutor(registry, RecordingAudit())
            ),
        )
        with pytest.raises(RuntimeError, match="wrong backend"):
            await use_case.execute(
                (ModelMessage("user", "Hello."),),
                preference=RoutePreference.LOCAL_ONLY,
                sensitivity=DataSensitivity.STANDARD,
                availability=BackendAvailability(cloud=False, local=True),
                mode=AgentMode.OBSERVER,
            )

    asyncio.run(scenario())


def test_cloud_model_does_not_receive_local_only_tool_schemas() -> None:
    async def scenario() -> None:
        async def handler(_: Mapping[str, object]) -> Mapping[str, object]:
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
        cloud = FakeModel(
            ModelBackend.CLOUD,
            ModelResponse(ModelBackend.CLOUD, "cloud-test", text="No private tools."),
        )
        use_case = RunAssistantTurn(
            models={ModelBackend.CLOUD: cloud},
            registry=registry,
            dispatcher=ToolCallDispatcher(
                ToolExecutor(registry, RecordingAudit())
            ),
        )
        result = await use_case.execute(
            (ModelMessage("user", "General question."),),
            preference=RoutePreference.CLOUD_PREFERRED,
            sensitivity=DataSensitivity.STANDARD,
            availability=BackendAvailability(cloud=True, local=False),
            mode=AgentMode.OBSERVER,
            provider=CloudProvider.DEEPSEEK,
        )
        assert result.backend is ModelBackend.CLOUD
        assert cloud.requests[0].tools == ()

    asyncio.run(scenario())



def test_assistant_turn_uses_explicit_yandex_or_gigachat_selection() -> None:
    async def scenario() -> None:
        registry = ToolRegistry()
        yandex = FakeModel(
            ModelBackend.CLOUD,
            ModelResponse(ModelBackend.CLOUD, "yandex-model", text="Yandex"),
        )
        gigachat = FakeModel(
            ModelBackend.CLOUD,
            ModelResponse(ModelBackend.CLOUD, "gigachat-model", text="GigaChat"),
        )
        use_case = RunAssistantTurn(
            models={
                CloudProvider.YANDEX: yandex,
                CloudProvider.GIGACHAT: gigachat,
            },
            registry=registry,
            dispatcher=ToolCallDispatcher(
                ToolExecutor(registry, RecordingAudit())
            ),
        )
        common = {
            "messages": (ModelMessage("user", "Hello."),),
            "preference": RoutePreference.CLOUD_PREFERRED,
            "sensitivity": DataSensitivity.STANDARD,
            "availability": BackendAvailability(cloud=True, local=False),
            "mode": AgentMode.OBSERVER,
        }
        yandex_result = await use_case.execute(**common, provider=CloudProvider.YANDEX)
        gigachat_result = await use_case.execute(**common, provider=CloudProvider.GIGACHAT)

        assert yandex_result.provider is CloudProvider.YANDEX
        assert yandex_result.response.model_id == "yandex-model"
        assert gigachat_result.provider is CloudProvider.GIGACHAT
        assert gigachat_result.response.model_id == "gigachat-model"
        assert len(yandex.requests) == 1
        assert len(gigachat.requests) == 1

    asyncio.run(scenario())



def test_assistant_turn_uses_explicit_deepseek_selection() -> None:
    async def scenario() -> None:
        registry = ToolRegistry()
        deepseek = FakeModel(
            ModelBackend.CLOUD,
            ModelResponse(ModelBackend.CLOUD, "deepseek-flash", text="DeepSeek"),
        )
        yandex = FakeModel(
            ModelBackend.CLOUD,
            ModelResponse(ModelBackend.CLOUD, "yandex-model", text="Yandex"),
        )
        use_case = RunAssistantTurn(
            models={
                CloudProvider.DEEPSEEK: deepseek,
                CloudProvider.YANDEX: yandex,
            },
            registry=registry,
            dispatcher=ToolCallDispatcher(
                ToolExecutor(registry, RecordingAudit())
            ),
        )
        result = await use_case.execute(
            (ModelMessage("user", "Compare two target curves."),),
            preference=RoutePreference.CLOUD_PREFERRED,
            sensitivity=DataSensitivity.STANDARD,
            availability=BackendAvailability(cloud=True, local=False),
            mode=AgentMode.OBSERVER,
            provider=CloudProvider.DEEPSEEK,
        )
        assert result.provider is CloudProvider.DEEPSEEK
        assert result.response.model_id == "deepseek-flash"
        assert len(deepseek.requests) == 1
        assert yandex.requests == []

    asyncio.run(scenario())



def test_assistant_does_not_substitute_an_unconfigured_cloud_provider() -> None:
    async def scenario() -> None:
        registry = ToolRegistry()
        yandex = FakeModel(
            ModelBackend.CLOUD,
            ModelResponse(ModelBackend.CLOUD, "yandex-model", text="Yandex"),
        )
        generic_cloud = FakeModel(
            ModelBackend.CLOUD,
            ModelResponse(ModelBackend.CLOUD, "generic-cloud", text="Generic"),
        )
        use_case = RunAssistantTurn(
            models={
                CloudProvider.YANDEX: yandex,
                ModelBackend.CLOUD: generic_cloud,
            },
            registry=registry,
            dispatcher=ToolCallDispatcher(
                ToolExecutor(registry, RecordingAudit())
            ),
        )
        with pytest.raises(RuntimeError, match="gigachat model adapter is not configured"):
            await use_case.execute(
                (ModelMessage("user", "Hello."),),
                preference=RoutePreference.CLOUD_PREFERRED,
                sensitivity=DataSensitivity.STANDARD,
                availability=BackendAvailability(cloud=True, local=False),
                mode=AgentMode.OBSERVER,
                provider=CloudProvider.GIGACHAT,
            )
        assert yandex.requests == []
        assert generic_cloud.requests == []

    asyncio.run(scenario())


def test_assistant_requires_explicit_provider_when_cloud_is_selected() -> None:
    async def scenario() -> None:
        registry = ToolRegistry()
        cloud = FakeModel(
            ModelBackend.CLOUD,
            ModelResponse(ModelBackend.CLOUD, "cloud-test", text="cloud"),
        )
        use_case = RunAssistantTurn(
            models={ModelBackend.CLOUD: cloud},
            registry=registry,
            dispatcher=ToolCallDispatcher(
                ToolExecutor(registry, RecordingAudit())
            ),
        )
        with pytest.raises(RuntimeError, match="explicitly selected"):
            await use_case.execute(
                (ModelMessage("user", "Hello."),),
                preference=RoutePreference.CLOUD_PREFERRED,
                sensitivity=DataSensitivity.STANDARD,
                availability=BackendAvailability(cloud=True, local=False),
                mode=AgentMode.OBSERVER,
            )
        assert cloud.requests == []

    asyncio.run(scenario())
