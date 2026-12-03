"""Provider model construction port."""
from __future__ import annotations

from typing import Protocol

from awavesq.application.ports.ai_model import AIModelPort, CloudProvider


class CloudModelFactoryPort(Protocol):
    """Build the explicitly selected cloud provider adapter."""

    def create(self, provider: CloudProvider) -> AIModelPort: ...
