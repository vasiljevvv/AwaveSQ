from __future__ import annotations

import json
from collections.abc import Mapping

import pytest

from awavesq.application.ports.ai_model import (
    ModelBackend,
    ModelMessage,
    ModelRequest,
    ModelTool,
)
from awavesq.infrastructure.ai_providers import (
    GigaChatConfig,
    GigaChatModel,
    DeepSeekConfig,
    DeepSeekModel,
    YandexAIConfig,
    YandexAIModel,
)


class FakeTransport:
    def __init__(self, responses: list[bytes]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def request(
        self,
        *,
        url: str,
        method: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout_seconds: float,
    ) -> bytes:
        self.calls.append(
            {
                "url": url,
                "method": method,
                "headers": dict(headers),
                "body": json.loads(body) if body and headers.get("Content-Type") == "application/json" else body,
                "timeout": timeout_seconds,
            }
        )
        return self.responses.pop(0)


def test_yandex_adapter_sends_project_and_function_schema() -> None:
    transport = FakeTransport(
        [
            json.dumps(
                {
                    "model": "yandexgpt-test",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call-1",
                                        "function": {
                                            "name": "read_status",
                                            "arguments": "{\"scope\":\"active\"}",
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                }
            ).encode()
        ]
    )
    model = YandexAIModel(
        YandexAIConfig("secret", "folder-1", "gpt://folder-1/yandexgpt/latest"),
        transport=transport,
    )
    request = ModelRequest(
        messages=(ModelMessage("user", "Check status"),),
        tools=(
            ModelTool(
                "read_status",
                "Read status",
                {"type": "object", "properties": {"scope": {"type": "string"}}},
            ),
        ),
    )

    import asyncio

    response = asyncio.run(model.complete(request))

    assert response.backend is ModelBackend.CLOUD
    assert response.tool_calls[0].name == "read_status"
    assert response.tool_calls[0].arguments == {"scope": "active"}
    sent = transport.calls[0]
    assert sent["url"] == "https://ai.api.cloud.yandex.net/v1/chat/completions"
    assert sent["headers"]["Authorization"] == "Api-Key secret"
    assert sent["headers"]["OpenAI-Project"] == "folder-1"
    assert sent["body"]["tools"][0]["function"]["name"] == "read_status"


def test_gigachat_refreshes_oauth_and_parses_function_call() -> None:
    transport = FakeTransport(
        [
            json.dumps({"access_token": "access-token", "expires_at": 10_000}).encode(),
            json.dumps(
                {
                    "model": "GigaChat-2",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "function_call": {
                                    "name": "read_status",
                                    "arguments": "{\"scope\":\"active\"}",
                                },
                            },
                            "finish_reason": "function_call",
                        }
                    ],
                }
            ).encode(),
        ]
    )
    model = GigaChatModel(
        GigaChatConfig("basic-key"),
        transport=transport,
        clock=lambda: 100.0,
    )
    request = ModelRequest(
        messages=(ModelMessage("user", "Check status"),),
        tools=(
            ModelTool(
                "read_status",
                "Read status",
                {"type": "object", "properties": {"scope": {"type": "string"}}},
            ),
        ),
    )

    import asyncio

    response = asyncio.run(model.complete(request))

    assert response.backend is ModelBackend.CLOUD
    assert response.tool_calls[0].name == "read_status"
    assert response.tool_calls[0].arguments == {"scope": "active"}
    assert transport.calls[0]["url"].endswith("/api/v2/oauth")
    assert transport.calls[0]["headers"]["Authorization"] == "Basic basic-key"
    assert transport.calls[1]["url"] == "https://api.giga.chat/v1/chat/completions"
    assert transport.calls[1]["headers"]["Authorization"] == "Bearer access-token"
    assert transport.calls[1]["body"]["functions"][0]["name"] == "read_status"
    assert transport.calls[1]["body"]["function_call"] == "auto"


def test_provider_config_rejects_non_https_endpoint() -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        YandexAIConfig("key", "folder", "model", endpoint="http://example.test")



def test_deepseek_adapter_uses_chat_completions_and_function_tools() -> None:
    transport = FakeTransport(
        [
            json.dumps(
                {
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call-deepseek-1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_status",
                                            "arguments": json.dumps({"scope": "active"}),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                }
            ).encode()
        ]
    )
    model = DeepSeekModel(DeepSeekConfig("secret"), transport=transport)
    request = ModelRequest(
        messages=(ModelMessage("user", "Check status"),),
        tools=(
            ModelTool(
                "read_status",
                "Read status",
                {"type": "object", "properties": {"scope": {"type": "string"}}},
            ),
        ),
    )

    import asyncio

    response = asyncio.run(model.complete(request))

    assert response.backend is ModelBackend.CLOUD
    assert response.model_id == "deepseek-flash"
    assert response.tool_calls[0].name == "read_status"
    assert response.tool_calls[0].arguments == {"scope": "active"}
    sent = transport.calls[0]
    assert sent["url"] == "https://api.deepseek.com/chat/completions"
    assert sent["headers"]["Authorization"] == "Bearer secret"
    assert sent["body"]["tools"][0]["function"]["name"] == "read_status"
    assert sent["body"]["tool_choice"] == "auto"
    assert sent["body"]["thinking"] == {"type": "disabled"}


def test_deepseek_non_tool_request_respects_thinking_setting() -> None:
    transport = FakeTransport(
        [
            json.dumps(
                {
                    "model": "deepseek-v4-pro",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "Ready."},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode()
        ]
    )
    model = DeepSeekModel(
        DeepSeekConfig("secret", model="deepseek-v4-pro", thinking_enabled=True),
        transport=transport,
    )

    import asyncio

    response = asyncio.run(
        model.complete(ModelRequest(messages=(ModelMessage("user", "Hello"),)))
    )
    assert response.text == "Ready."
    assert transport.calls[0]["body"]["thinking"] == {"type": "enabled"}


def test_deepseek_config_rejects_invalid_endpoint_and_boolean_timeout() -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        DeepSeekConfig("secret", endpoint="http://api.deepseek.com")
    with pytest.raises(ValueError, match="timeout_seconds"):
        DeepSeekConfig("secret", timeout_seconds=True)



def test_provider_configurations_do_not_expose_secrets_in_repr() -> None:
    configs = (
        YandexAIConfig("yandex-secret", "folder", "gpt://folder/model"),
        GigaChatConfig("gigachat-secret"),
        DeepSeekConfig("deepseek-secret"),
    )
    for config, secret in zip(
        configs,
        ("yandex-secret", "gigachat-secret", "deepseek-secret"),
        strict=True,
    ):
        assert secret not in repr(config)


def test_provider_configs_reject_boolean_timeouts() -> None:
    with pytest.raises(ValueError, match="timeout_seconds"):
        YandexAIConfig("key", "folder", "gpt://folder/model", timeout_seconds=True)
    with pytest.raises(ValueError, match="timeout_seconds"):
        GigaChatConfig("key", timeout_seconds=True)
    with pytest.raises(ValueError, match="timeout_seconds"):
        DeepSeekConfig("key", timeout_seconds=True)



def test_gigachat_rejects_expired_oauth_token() -> None:
    transport = FakeTransport(
        [json.dumps({"access_token": "expired", "expires_at": 100}).encode()]
    )
    model = GigaChatModel(
        GigaChatConfig("basic-key"),
        transport=transport,
        clock=lambda: 100.0,
    )
    import asyncio

    with pytest.raises(RuntimeError, match="OAuth response is invalid"):
        asyncio.run(
            model.complete(ModelRequest(messages=(ModelMessage("user", "Hello"),)))
        )


def test_http_error_does_not_echo_provider_response_body(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import urllib.error

    from awavesq.infrastructure.ai_providers import UrllibTransport

    secret_fragment = "sensitive-prompt-fragment"

    def fail_request(*args: object, **kwargs: object) -> object:
        raise urllib.error.HTTPError(
            "https://provider.invalid",
            400,
            "Bad Request",
            {},
            io.BytesIO(secret_fragment.encode()),
        )

    monkeypatch.setattr("urllib.request.urlopen", fail_request)
    with pytest.raises(RuntimeError, match="HTTP error 400") as captured:
        UrllibTransport().request(
            url="https://provider.invalid",
            method="POST",
            headers={},
            body=b"{}",
            timeout_seconds=5,
        )
    assert secret_fragment not in str(captured.value)
