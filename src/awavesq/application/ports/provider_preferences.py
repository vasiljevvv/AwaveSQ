"""Persistence port for non-secret cloud provider preferences."""
from __future__ import annotations

from typing import Protocol

from awavesq.application.agent.provider_preferences import CloudProviderPreferences


class CloudProviderPreferencesPort(Protocol):
    def load(self) -> CloudProviderPreferences: ...

    def save(self, preferences: CloudProviderPreferences) -> None: ...
