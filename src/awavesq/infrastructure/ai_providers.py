"""HTTP adapters for Yandex AI Studio, Sber GigaChat, and DeepSeek.

Credentials are injected by the composition root; this module never reads
environment variables, project files, or a credential store directly.
"""
from __future__ import annotations

import asyncio
import json
import math
import ssl
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlencode, urlsplit

from awavesq.application.ports.ai_model import (
    ModelBackend,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelToolCall,
)


class HttpTransport(Protocol):
    def request(
        self,
        *,
        url: str,
        method: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout_seconds: float,
    ) -> bytes: ...


class UrllibTransport:
    """Small stdlib HTTPS transport with bounded timeout and response size."""

    def __init__(
        self,
        *,
        ssl_context: ssl.SSLContext | None = None,
        max_response_bytes: int = 8 * 1024 * 1024,
    ) -> None:
        if isinstance(max_response_bytes, bool) or not isinstance(max_response_bytes, int):
            raise TypeError("max_response_bytes must be an integer.")
        if not 1 <= max_response_bytes <= 64 * 1024 * 1024:
            raise ValueError("max_response_bytes must be in 1..67108864.")
        self._ssl_context = ssl_context or ssl.create_default_context()
        self._max_response_bytes = max_response_bytes

    def request(
        self,
        *,
        url: str,
        method: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout_seconds: float,
    ) -> bytes:
        request = urllib.request.Request(
            url, data=body, headers=dict(headers), method=method
        )
        try:
            with urllib.request.urlopen(
                request, timeout=timeout_seconds, context=self._ssl_context
            ) as response:
                payload = response.read(self._max_response_bytes + 1)
                if len(payload) > self._max_response_bytes:
                    raise RuntimeError("AI provider response exceeds the configured size limit.")
                return payload
        except urllib.error.HTTPError as exc:
            # Provider error bodies can echo request fragments or other sensitive
            # context. Keep diagnostics to the status code only and close the body.
            status = exc.code
            exc.close()
            raise RuntimeError(f"AI provider HTTP error {status}.") from None
        except urllib.error.URLError as exc:
            raise RuntimeError("AI provider connection failed.") from exc


@dataclass(frozen=True, slots=True)
class YandexAIConfig:
    api_key: str = field(repr=False)
    folder_id: str
    model_uri: str
    endpoint: str = "https://ai.api.cloud.yandex.net"
    timeout_seconds: float = 60.0

    def __post_init__(self) -> None:
        for name in ("api_key", "folder_id", "model_uri", "endpoint"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        parsed = urlsplit(self.endpoint)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Yandex endpoint must be a valid HTTPS URL without user info.")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or not 1 <= self.timeout_seconds <= 300
        ):
            raise ValueError("timeout_seconds must be finite and in 1..300.")


@dataclass(frozen=True, slots=True)
class GigaChatConfig:
    authorization_key: str = field(repr=False)
    scope: str = "GIGACHAT_API_PERS"
    model: str = "GigaChat-2"
    api_endpoint: str = "https://api.giga.chat"
    oauth_endpoint: str = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    timeout_seconds: float = 60.0

    def __post_init__(self) -> None:
        if not isinstance(self.authorization_key, str) or not self.authorization_key.strip():
            raise ValueError("authorization_key must be a non-empty string.")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string.")
        if not isinstance(self.scope, str) or self.scope not in {
            "GIGACHAT_API_PERS",
            "GIGACHAT_API_B2B",
            "GIGACHAT_API_CORP",
        }:
            raise ValueError("Unsupported GigaChat API scope.")
        for endpoint in (self.api_endpoint, self.oauth_endpoint):
            parsed = urlsplit(endpoint) if isinstance(endpoint, str) else None
            if (
                parsed is None
                or parsed.scheme != "https"
                or not parsed.hostname
                or parsed.username
                or parsed.password
            ):
                raise ValueError("GigaChat endpoints must be valid HTTPS URLs without user info.")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or not 1 <= self.timeout_seconds <= 300
        ):
            raise ValueError("timeout_seconds must be finite and in 1..300.")


@dataclass(frozen=True, slots=True)
class DeepSeekConfig:
    """DeepSeek API configuration. The API key is supplied by the credential store."""

    api_key: str = field(repr=False)
    model: str = "deepseek-flash"
    endpoint: str = "https://api.deepseek.com"
    timeout_seconds: float = 60.0
    thinking_enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise ValueError("api_key must be a non-empty string.")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string.")
        parsed = urlsplit(self.endpoint) if isinstance(self.endpoint, str) else None
        if (
            parsed is None
            or parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            raise ValueError("DeepSeek endpoint must be a valid HTTPS URL without user info.")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or not 1 <= self.timeout_seconds <= 300
        ):
            raise ValueError("timeout_seconds must be finite and in 1..300.")
        if not isinstance(self.thinking_enabled, bool):
            raise TypeError("thinking_enabled must be a boolean.")


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _plain_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _plain_json(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(child) for child in value]
    return value


def _tool_payload(request: ModelRequest) -> list[dict[str, object]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": _plain_json(tool.input_schema),
            },
        }
        for tool in request.tools
    ]


def _messages_payload(messages: tuple[ModelMessage, ...]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for message in messages:
        item: dict[str, object] = {"role": message.role, "content": message.content}
        if message.tool_call_id is not None:
            item["tool_call_id"] = message.tool_call_id
        result.append(item)
    return result


def _parse_response(payload: bytes, backend: ModelBackend, fallback_model: str) -> ModelResponse:
    try:
        data = json.loads(payload)
        choice = data["choices"][0]
        message = choice["message"]
        raw_calls = message.get("tool_calls") or []
        legacy_call = message.get("function_call")
        if legacy_call and not raw_calls:
            raw_calls = [{"id": str(uuid.uuid4()), "function": legacy_call}]
        calls: list[ModelToolCall] = []
        for call in raw_calls:
            function = call["function"]
            arguments = function["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, Mapping):
                raise ValueError("Tool arguments must be a JSON object.")
            calls.append(
                ModelToolCall(
                    call_id=str(call.get("id") or uuid.uuid4()),
                    name=str(function["name"]),
                    arguments=dict(arguments),
                )
            )
        text = message.get("content") or ""
        if not isinstance(text, str):
            raise ValueError("Assistant content must be text.")
        return ModelResponse(
            backend=backend,
            model_id=str(data.get("model") or fallback_model),
            text=text,
            tool_calls=tuple(calls),
            finish_reason=str(choice.get("finish_reason") or "stop"),
        )
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("AI provider returned an invalid chat-completion response.") from exc


class YandexAIModel:
    """Yandex AI Studio Chat Completions adapter with function calling."""

    def __init__(
        self,
        config: YandexAIConfig,
        *,
        transport: HttpTransport | None = None,
    ) -> None:
        self._config = config
        self._transport = transport or UrllibTransport()

    async def complete(self, request: ModelRequest) -> ModelResponse:
        return await asyncio.to_thread(self._complete_sync, request)

    def _complete_sync(self, request: ModelRequest) -> ModelResponse:
        body: dict[str, object] = {
            "model": self._config.model_uri,
            "messages": _messages_payload(request.messages),
            "max_completion_tokens": request.response_token_limit,
        }
        if request.tools:
            body["tools"] = _tool_payload(request)
            body["tool_choice"] = "auto"
        payload = self._transport.request(
            url=self._config.endpoint.rstrip("/") + "/v1/chat/completions",
            method="POST",
            headers={
                "Authorization": "Api-Key " + self._config.api_key,
                "OpenAI-Project": self._config.folder_id,
                "Content-Type": "application/json",
            },
            body=_json_bytes(body),
            timeout_seconds=self._config.timeout_seconds,
        )
        return _parse_response(payload, ModelBackend.CLOUD, self._config.model_uri)


class GigaChatModel:
    """Sber GigaChat REST adapter with OAuth token refresh and function calling."""

    def __init__(
        self,
        config: GigaChatConfig,
        *,
        transport: HttpTransport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._config = config
        self._transport = transport or UrllibTransport()
        self._clock = clock
        self._token: str | None = None
        self._token_expires_at = 0.0
        self._token_lock = threading.Lock()

    async def complete(self, request: ModelRequest) -> ModelResponse:
        return await asyncio.to_thread(self._complete_sync, request)

    def _access_token(self) -> str:
        with self._token_lock:
            if self._token and self._clock() < self._token_expires_at - 60:
                return self._token
            payload = urlencode({"scope": self._config.scope}).encode("ascii")
            response = self._transport.request(
                url=self._config.oauth_endpoint,
                method="POST",
                headers={
                    "Authorization": "Basic " + self._config.authorization_key,
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Accept": "application/json",
                    "RqUID": str(uuid.uuid4()),
                },
                body=payload,
                timeout_seconds=self._config.timeout_seconds,
            )
            try:
                data = json.loads(response)
                token = data["access_token"]
                expires_at = float(data["expires_at"])
                if not isinstance(token, str) or not token:
                    raise ValueError("Empty token.")
                if not math.isfinite(expires_at) or expires_at <= self._clock() + 60:
                    raise ValueError("OAuth token expiry is invalid or too close.")
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise RuntimeError("GigaChat OAuth response is invalid.") from exc
            self._token = token
            self._token_expires_at = expires_at
            return token

    def _complete_sync(self, request: ModelRequest) -> ModelResponse:
        body: dict[str, object] = {
            "model": self._config.model,
            "messages": _messages_payload(request.messages),
            "max_tokens": request.response_token_limit,
        }
        if request.tools:
            body["functions"] = [
                {
                    "name": tool["function"]["name"],
                    "description": tool["function"]["description"],
                    "parameters": tool["function"]["parameters"],
                }
                for tool in _tool_payload(request)
            ]
            body["function_call"] = "auto"
        payload = self._transport.request(
            url=self._config.api_endpoint.rstrip("/") + "/v1/chat/completions",
            method="POST",
            headers={
                "Authorization": "Bearer " + self._access_token(),
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            body=_json_bytes(body),
            timeout_seconds=self._config.timeout_seconds,
        )
        return _parse_response(payload, ModelBackend.CLOUD, self._config.model)


class DeepSeekModel:
    """DeepSeek Chat Completions adapter using its OpenAI-compatible wire format.

    AwaveSQ's current provider-neutral message contract does not preserve
    DeepSeek's reasoning_content field for subsequent tool turns. To avoid
    creating an invalid partial thinking transcript, tool-enabled requests use
    the documented non-thinking tool-call flow. Ordinary turns can use thinking.
    """

    def __init__(
        self,
        config: DeepSeekConfig,
        *,
        transport: HttpTransport | None = None,
    ) -> None:
        self._config = config
        self._transport = transport or UrllibTransport()

    async def complete(self, request: ModelRequest) -> ModelResponse:
        return await asyncio.to_thread(self._complete_sync, request)

    def _complete_sync(self, request: ModelRequest) -> ModelResponse:
        body: dict[str, object] = {
            "model": self._config.model,
            "messages": _messages_payload(request.messages),
            "max_tokens": request.response_token_limit,
            "thinking": {
                "type": (
                    "disabled"
                    if request.tools
                    else "enabled" if self._config.thinking_enabled else "disabled"
                )
            },
        }
        if request.tools:
            body["tools"] = _tool_payload(request)
            body["tool_choice"] = "auto"
        payload = self._transport.request(
            url=self._config.endpoint.rstrip("/") + "/chat/completions",
            method="POST",
            headers={
                "Authorization": "Bearer " + self._config.api_key,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            body=_json_bytes(body),
            timeout_seconds=self._config.timeout_seconds,
        )
        return _parse_response(payload, ModelBackend.CLOUD, self._config.model)

