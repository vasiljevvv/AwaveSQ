"""Application-facing interface for cloud provider settings and credentials."""
from __future__ import annotations

from typing import Protocol

from awavesq.application.agent.provider_preferences import CloudProviderPreferences
from awavesq.application.ports.ai_model import CloudProvider
from awavesq.application.use_cases.ai_provider_check import CloudProviderCheckResult


class CloudProviderSettingsPort(Protocol):
    """Use-case boundary consumed by desktop settings UI; never exposes storage APIs."""

    def load_preferences(self) -> CloudProviderPreferences: ...

    def save_preferences(self, preferences: CloudProviderPreferences) -> None: ...

    def credential_is_configured(self, provider: CloudProvider) -> bool: ...

    def save_credential(self, provider: CloudProvider, secret: str) -> None: ...

    def delete_credential(self, provider: CloudProvider) -> None: ...

    async def check_connection(self, provider: CloudProvider) -> CloudProviderCheckResult: ...
