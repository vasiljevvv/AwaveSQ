"""Secure credential storage port; implementations belong in infrastructure."""
from __future__ import annotations

from typing import Protocol


class CredentialStorePort(Protocol):
    """Store opaque secrets outside project files and application settings."""

    def get_secret(self, service: str, account: str) -> str | None: ...

    def set_secret(self, service: str, account: str, secret: str) -> None: ...

    def delete_secret(self, service: str, account: str) -> None: ...
