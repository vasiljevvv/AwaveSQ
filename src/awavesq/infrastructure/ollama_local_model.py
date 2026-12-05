"""Loopback-only Ollama adapter for local, offline-capable inference.

The adapter intentionally rejects non-loopback endpoints. Its default HTTP
transport disables proxy use and redirects, preventing a local inference
request from being forwarded to a remote host.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import math
import ssl
import urllib.error
import urllib.request
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit

from awavesq.application.ports.ai_model import (
    ModelBackend,
    ModelRequest,
    ModelResponse,
    ModelToolCall,
)


class LocalHttpTransport(Protocol):
    def request(
        self,
        *,
        url: str,
        body: bytes,
        timeout_seconds: float,
    ) -> bytes: ...


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OllamaLocalTransport:
    """Bounded HTTP transport restricted to a loopback Ollama service."""

    def __init__(
        self,
        *,
        max_response_bytes: int = 8 * 1024 * 1024,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        if isinstance(max_response_bytes, bool) or not isinstance(max_response_bytes, int):
            raise TypeError("max_response_bytes must be an integer.")
        if not 1 <= max_response_bytes <= 64 * 1024 * 1024:
            raise ValueError("max_response_bytes must be in 1..67108864.")
        self._max_response_bytes = max_response_bytes
        self._ssl_context = ssl_context or ssl.create_default_context()

    def request(self, *, url: str, body: bytes, timeout_seconds: float) -> bytes:
        parsed = urlsplit(url)
        _validate_loopback_url(parsed)
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler(),
            urllib.request.HTTPSHandler(context=self._ssl_context),
        )
        try:
            with opener.open(request, timeout=timeout_seconds) as response:
                if response.geturl() != url:
                    raise RuntimeError("Local model endpoint redirect was rejected.")
                payload = response.read(self._max_response_bytes + 1)
                if len(payload) > self._max_response_bytes:
                    raise RuntimeError("Local model response exceeds the configured size limit.")
                return payload
        except urllib.error.HTTPError as exc:
            status = exc.code
            exc.close()
            raise RuntimeError(f"Local model HTTP error {status}.") from None
        except urllib.error.URLError as exc:
            raise RuntimeError("Local model connection failed.") from exc


def _validate_loopback_url(parsed) -> None:
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Ollama endpoint must use HTTP(S) and include a hostname.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Ollama endpoint must not contain credentials, query, or fragment.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Ollama endpoint contains an invalid port.") from exc
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("Ollama endpoint port must be in 1..65535.")
    host = parsed.hostname.lower()
    if host == "localhost":
        return
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError("Ollama endpoint must resolve to a loopback host literal.") from exc
    if not address.is_loopback:
        raise ValueError("Ollama endpoint must be loopback-only.")


@dataclass(frozen=True, slots=True)
class OllamaLocalConfig:
    model: str
    endpoint: str = "http://127.0.0.1:11434"
    timeout_seconds: float = 180.0

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip() or len(self.model) > 256:
            raise ValueError("model must be a non-empty string of at most 256 characters.")
        if not isinstance(self.endpoint, str) or not self.endpoint.strip():
            raise ValueError("endpoint must be a non-empty string.")
        parsed = urlsplit(self.endpoint)
        _validate_loopback_url(parsed)
        if parsed.path not in {"", "/"}:
            raise ValueError("Ollama endpoint must be a base URL without a path.")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or not 1 <= self.timeout_seconds <= 600
        ):
            raise ValueError("timeout_seconds must be finite and in 1..600.")

    @property
    def chat_url(self) -> str:
        return self.endpoint.rstrip("/") + "/api/chat"


class OllamaLocalModel:
    """Translate AwaveSQ model requests to Ollama's non-streaming chat API."""

    def __init__(
        self,
        config: OllamaLocalConfig,
        transport: LocalHttpTransport | None = None,
    ) -> None:
        self._config = config
        self._transport = transport or OllamaLocalTransport()

    async def complete(self, request: ModelRequest) -> ModelResponse:
        if not isinstance(request, ModelRequest):
            raise TypeError("request must be a ModelRequest.")
        return await asyncio.to_thread(self._complete_sync, request)

    def _complete_sync(self, request: ModelRequest) -> ModelResponse:
        messages = [
            {"role": message.role, "content": message.content}
            for message in request.messages
        ]
        payload: dict[str, object] = {
            "model": self._config.model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": request.response_token_limit},
        }
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": dict(tool.input_schema),
                    },
                }
                for tool in request.tools
            ]
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(body) > 4 * 1024 * 1024:
            raise ValueError("Local model request exceeds the 4 MiB size limit.")
        raw = self._transport.request(
            url=self._config.chat_url,
            body=body,
            timeout_seconds=float(self._config.timeout_seconds),
        )
        try:
            decoded = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Local model returned invalid JSON.") from exc
        if not isinstance(decoded, dict):
            raise RuntimeError("Local model returned an invalid response object.")
        message = decoded.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("Local model response has no message object.")
        text = message.get("content", "")
        if not isinstance(text, str):
            raise RuntimeError("Local model response content must be text.")
        raw_calls = message.get("tool_calls", [])
        if not isinstance(raw_calls, list) or len(raw_calls) > 16:
            raise RuntimeError("Local model returned an invalid number of tool calls.")
        calls: list[ModelToolCall] = []
        for item in raw_calls:
            if not isinstance(item, dict):
                raise RuntimeError("Local model returned an invalid tool call.")
            function = item.get("function")
            if not isinstance(function, dict):
                raise RuntimeError("Local model returned an invalid tool function.")
            name = function.get("name")
            arguments = function.get("arguments")
            if (
                not isinstance(name, str)
                or not name
                or not isinstance(arguments, Mapping)
                or not all(isinstance(key, str) for key in arguments)
            ):
                raise RuntimeError("Local model returned invalid tool arguments.")
            calls.append(
                ModelToolCall(
                    call_id=uuid.uuid4().hex,
                    name=name,
                    arguments=dict(arguments),
                )
            )
        model_id = decoded.get("model", self._config.model)
        if not isinstance(model_id, str) or not model_id:
            raise RuntimeError("Local model response has an invalid model identifier.")
        done_reason = decoded.get("done_reason", "stop")
        if not isinstance(done_reason, str):
            done_reason = "stop"
        return ModelResponse(
            backend=ModelBackend.LOCAL,
            model_id=model_id,
            text=text,
            tool_calls=tuple(calls),
            finish_reason=done_reason,
        )
