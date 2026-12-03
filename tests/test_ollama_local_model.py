from __future__ import annotations

import asyncio
import json

import pytest

from awavesq.application.ports.ai_model import (
    ModelBackend,
    ModelMessage,
    ModelRequest,
    ModelTool,
)
from awavesq.infrastructure.ollama_local_model import (
    OllamaLocalConfig,
    OllamaLocalModel,
)


class RecordingTransport:
    def __init__(self, response: bytes) -> None:
        self.response = response
        self.calls: list[dict[str, object]] = []

    def request(self, *, url: str, body: bytes, timeout_seconds: float) -> bytes:
        self.calls.append(
            {
                "url": url,
                "payload": json.loads(body),
                "timeout_seconds": timeout_seconds,
            }
        )
        return self.response


def test_ollama_adapter_maps_text_request_and_response() -> None:
    transport = RecordingTransport(
        b'{"model":"qwen3:8b","message":{"role":"assistant","content":"Local answer"},'
        b'"done":true,"done_reason":"stop"}'
    )
    model = OllamaLocalModel(
        OllamaLocalConfig(model="qwen3:8b"),
        transport,
    )
    request = ModelRequest(
        messages=(
            ModelMessage(role="system", content="Be precise."),
            ModelMessage(role="user", content="Explain LR24."),
        ),
        response_token_limit=321,
    )

    result = asyncio.run(model.complete(request))

    assert result.backend is ModelBackend.LOCAL
    assert result.model_id == "qwen3:8b"
    assert result.text == "Local answer"
    assert result.tool_calls == ()
    assert transport.calls[0]["url"] == "http://127.0.0.1:11434/api/chat"
    payload = transport.calls[0]["payload"]
    assert payload["stream"] is False
    assert payload["options"] == {"num_predict": 321}
    assert payload["messages"][1] == {"role": "user", "content": "Explain LR24."}


def test_ollama_adapter_translates_tool_calls() -> None:
    transport = RecordingTransport(
        b'{"model":"qwen3:8b","message":{"role":"assistant","content":"",'
        b'"tool_calls":[{"function":{"name":"get_project_summary",'
        b'"arguments":{"include_measurements":true}}}]}}'
    )
    model = OllamaLocalModel(OllamaLocalConfig(model="qwen3:8b"), transport)
    tool = ModelTool(
        name="get_project_summary",
        description="Read project metadata.",
        input_schema={
            "type": "object",
            "properties": {"include_measurements": {"type": "boolean"}},
            "required": ["include_measurements"],
            "additionalProperties": False,
        },
        requires_local=True,
    )

    result = asyncio.run(
        model.complete(
            ModelRequest(
                messages=(ModelMessage(role="user", content="Summarize project"),),
                tools=(tool,),
            )
        )
    )

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "get_project_summary"
    assert result.tool_calls[0].arguments == {"include_measurements": True}
    payload = transport.calls[0]["payload"]
    assert payload["tools"][0]["function"]["name"] == "get_project_summary"


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://api.example.com",
        "http://192.168.1.10:11434",
        "http://localhost.evil.example:11434",
        "http://user:pass@127.0.0.1:11434",
        "http://127.0.0.1:11434/path",
        "http://127.0.0.1:11434?redirect=1",
        "http://127.0.0.1:bad-port",
    ],
)
def test_ollama_config_rejects_non_loopback_or_ambiguous_endpoint(endpoint: str) -> None:
    with pytest.raises(ValueError):
        OllamaLocalConfig(model="qwen3:8b", endpoint=endpoint)


def test_ollama_config_rejects_invalid_timeout_and_model() -> None:
    with pytest.raises(ValueError):
        OllamaLocalConfig(model=" ")
    with pytest.raises(ValueError):
        OllamaLocalConfig(model="qwen3:8b", timeout_seconds=float("inf"))


def test_ollama_adapter_rejects_malformed_tool_calls() -> None:
    transport = RecordingTransport(
        b'{"model":"qwen3:8b","message":{"content":"",'
        b'"tool_calls":[{"function":{"name":"x","arguments":[]}}]}}'
    )
    model = OllamaLocalModel(OllamaLocalConfig(model="qwen3:8b"), transport)

    with pytest.raises(RuntimeError, match="invalid tool arguments"):
        asyncio.run(
            model.complete(
                ModelRequest(messages=(ModelMessage(role="user", content="run"),))
            )
        )
