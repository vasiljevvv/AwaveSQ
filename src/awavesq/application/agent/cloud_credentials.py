"""Application service for provider API credentials."""
from __future__ import annotations

from awavesq.application.ports.ai_model import CloudProvider
from awavesq.application.ports.credentials import CredentialStorePort


class CloudProviderCredentials:
    """Manage provider secrets without exposing storage details to the UI."""

    SERVICE_NAME = "AwaveSQ.CloudAI"

    def __init__(self, store: CredentialStorePort) -> None:
        self._store = store

    @staticmethod
    def _account(provider: CloudProvider) -> str:
        if not isinstance(provider, CloudProvider):
            raise TypeError("provider must be a CloudProvider.")
        return provider.value

    def save(self, provider: CloudProvider, secret: str) -> None:
        account = self._account(provider)
        if not isinstance(secret, str) or not secret.strip():
            raise ValueError("Provider credential must be a non-empty string.")
        if len(secret.encode("utf-8")) > 2_560:
            raise ValueError("Provider credential exceeds the OS credential-store limit.")
        self._store.set_secret(self.SERVICE_NAME, account, secret)

    def load(self, provider: CloudProvider) -> str | None:
        return self._store.get_secret(self.SERVICE_NAME, self._account(provider))

    def delete(self, provider: CloudProvider) -> None:
        self._store.delete_secret(self.SERVICE_NAME, self._account(provider))

    def is_configured(self, provider: CloudProvider) -> bool:
        return self.load(provider) is not None
