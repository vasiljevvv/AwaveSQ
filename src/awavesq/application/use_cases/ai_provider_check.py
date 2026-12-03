"""Explicit, data-free connectivity check for a selected cloud provider."""
from __future__ import annotations

import time
from dataclasses import dataclass

from awavesq.application.ports.ai_model import (
    CloudProvider,
    ModelBackend,
    ModelMessage,
    ModelRequest,
)
from awavesq.application.ports.cloud_model_factory import CloudModelFactoryPort


@dataclass(frozen=True, slots=True)
class CloudProviderCheckResult:
    provider: CloudProvider
    model_id: str
    latency_seconds: float


class CheckCloudProviderConnection:
    """Send a minimal synthetic prompt; never include project or measurement data."""

    def __init__(self, factory: CloudModelFactoryPort) -> None:
        self._factory = factory

    async def execute(self, provider: CloudProvider) -> CloudProviderCheckResult:
        if not isinstance(provider, CloudProvider):
            raise TypeError("provider must be a CloudProvider.")
        model = self._factory.create(provider)
        started = time.perf_counter()
        response = await model.complete(
            ModelRequest(
                messages=(
                    ModelMessage("user", "Reply with the single word OK."),
                ),
                response_token_limit=8,
            )
        )
        elapsed = time.perf_counter() - started
        from awavesq.application.ports.ai_model import ModelResponse

        if not isinstance(response, ModelResponse):
            raise TypeError("AI model adapter must return ModelResponse.")
        if response.backend is not ModelBackend.CLOUD:
            raise RuntimeError("Selected provider returned a non-cloud response.")
        if response.tool_calls:
            raise RuntimeError("Connectivity check unexpectedly returned tool calls.")
        if not response.text.strip():
            raise RuntimeError("Provider returned an empty connectivity-check response.")
        return CloudProviderCheckResult(
            provider=provider,
            model_id=response.model_id,
            latency_seconds=elapsed,
        )
