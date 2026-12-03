"""Provider-neutral AI model contracts for the application layer.

Concrete cloud and local adapters belong in infrastructure. Domain and core
must never depend on an AI SDK or provider-specific message format.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol


class ModelBackend(StrEnum):
    CLOUD = "cloud"
    LOCAL = "local"


class CloudProvider(StrEnum):
    YANDEX = "yandex"
    GIGACHAT = "gigachat"
    DEEPSEEK = "deepseek"


class RoutePreference(StrEnum):
    AUTO = "auto"
    LOCAL_ONLY = "local_only"
    CLOUD_PREFERRED = "cloud_preferred"


class DataSensitivity(StrEnum):
    """Controls whether project context may leave the user's machine."""

    STANDARD = "standard"
    SENSITIVE = "sensitive"


@dataclass(frozen=True, slots=True)
class ModelMessage:
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_call_id: str | None = None


@dataclass(frozen=True, slots=True)
class ModelTool:
    """Provider-neutral JSON-schema description of one allowlisted tool."""

    name: str
    description: str
    input_schema: Mapping[str, object]
    requires_confirmation: bool = False
    requires_local: bool = False


@dataclass(frozen=True, slots=True)
class ModelToolCall:
    call_id: str
    name: str
    arguments: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class ModelRequest:
    messages: tuple[ModelMessage, ...]
    tools: tuple[ModelTool, ...] = ()
    response_token_limit: int = 2_000


@dataclass(frozen=True, slots=True)
class ModelResponse:
    backend: ModelBackend
    model_id: str
    text: str = ""
    tool_calls: tuple[ModelToolCall, ...] = ()
    finish_reason: str = "stop"


@dataclass(frozen=True, slots=True)
class BackendAvailability:
    cloud: bool
    local: bool


def select_backend(
    preference: RoutePreference,
    sensitivity: DataSensitivity,
    availability: BackendAvailability,
) -> ModelBackend:
    """Select a backend without ever routing sensitive context to the cloud.

    AUTO prefers cloud for standard context and local for sensitive context.
    CLOUD_PREFERRED falls back to local when cloud is unavailable or disallowed.
    LOCAL_ONLY never falls back to cloud.
    """
    if not isinstance(preference, RoutePreference):
        raise TypeError("preference must be a RoutePreference.")
    if not isinstance(sensitivity, DataSensitivity):
        raise TypeError("sensitivity must be a DataSensitivity.")
    if not isinstance(availability, BackendAvailability):
        raise TypeError("availability must be BackendAvailability.")

    cloud_allowed = sensitivity is DataSensitivity.STANDARD
    if preference is RoutePreference.LOCAL_ONLY:
        selected = ModelBackend.LOCAL if availability.local else None
    elif preference is RoutePreference.CLOUD_PREFERRED:
        if cloud_allowed and availability.cloud:
            selected = ModelBackend.CLOUD
        else:
            selected = ModelBackend.LOCAL if availability.local else None
    else:
        if sensitivity is DataSensitivity.SENSITIVE:
            selected = ModelBackend.LOCAL if availability.local else None
        elif availability.cloud:
            selected = ModelBackend.CLOUD
        else:
            selected = ModelBackend.LOCAL if availability.local else None

    if selected is None:
        raise RuntimeError(
            "No permitted AI backend is available for the selected privacy policy."
        )
    return selected


class AIModelPort(Protocol):
    """Async interface implemented by cloud and local infrastructure adapters."""

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """Return text and/or structured tool calls for a validated request."""
        ...
