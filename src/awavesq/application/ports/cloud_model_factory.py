"""Provider model construction port and connection-check result."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from awavesq.application.ports.ai_model import AIModelPort, CloudProvider


@dataclass(frozen=True, slots=True)
class CloudProviderCheckResult:
    provider: CloudProvider
    model_id: str
    latency_seconds: float


class CloudModelFactoryPort(Protocol):
    """Build the explicitly selected cloud provider adapter."""

    def create(self, provider: CloudProvider) -> AIModelPort: ...
