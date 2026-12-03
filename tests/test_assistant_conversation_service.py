from __future__ import annotations

import asyncio

import pytest

from awavesq.application.agent.assistant import AssistantTurnResult
from awavesq.application.agent.policy import AgentMode
from awavesq.application.ports.ai_model import (
    CloudProvider,
    DataSensitivity,
    ModelBackend,
    ModelMessage,
    ModelResponse,
    RoutePreference,
)
from awavesq.infrastructure.assistant_conversation import (
    ConfiguredAssistantConversationService,
)


class FakeRuntime:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def execute(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        return AssistantTurnResult(
            mode=kwargs["mode"],
            backend=ModelBackend.CLOUD,
            provider=CloudProvider.YANDEX,
            response=ModelResponse(
                backend=ModelBackend.CLOUD,
                model_id="service-test",
                text="response",
            ),
            tool_results=(),
        )


class FakeRuntimeFactory:
    def __init__(self) -> None:
        self.runtime = FakeRuntime()
        self.build_count = 0

    def build(self) -> FakeRuntime:
        self.build_count += 1
        return self.runtime


def test_assistant_service_requires_cloud_consent_before_runtime_creation() -> None:
    factory = FakeRuntimeFactory()
    service = ConfiguredAssistantConversationService(factory)  # type: ignore[arg-type]

    with pytest.raises(PermissionError, match="cloud_consent_required"):
        asyncio.run(
            service.send(
                (ModelMessage(role="user", content="Hello"),),
                mode=AgentMode.OBSERVER,
                allow_cloud=False,
            )
        )

    assert factory.build_count == 0
    assert factory.runtime.calls == []


def test_assistant_service_routes_only_consented_conversation_to_cloud() -> None:
    factory = FakeRuntimeFactory()
    service = ConfiguredAssistantConversationService(factory)  # type: ignore[arg-type]
    messages = (ModelMessage(role="user", content="Explain the target curve."),)

    result = asyncio.run(
        service.send(
            messages,
            mode=AgentMode.ADVISOR,
            allow_cloud=True,
        )
    )

    assert factory.build_count == 1
    assert result.response.text == "response"
    assert factory.runtime.calls == [
        {
            "messages": messages,
            "preference": RoutePreference.CLOUD_PREFERRED,
            "sensitivity": DataSensitivity.STANDARD,
            "mode": AgentMode.ADVISOR,
        }
    ]


def test_assistant_service_rejects_non_boolean_consent() -> None:
    service = ConfiguredAssistantConversationService(FakeRuntimeFactory())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="allow_cloud"):
        asyncio.run(
            service.send(
                (ModelMessage(role="user", content="Hello"),),
                mode=AgentMode.OBSERVER,
                allow_cloud=1,  # type: ignore[arg-type]
            )
        )
