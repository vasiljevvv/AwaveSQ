from __future__ import annotations

import sys
import uuid

import pytest

from awavesq.application.agent.cloud_credentials import CloudProviderCredentials
from awavesq.application.ports.ai_model import CloudProvider
from awavesq.infrastructure.windows_credentials import WindowsCredentialStore


class FakeCredentialStore:
    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}

    def get_secret(self, service: str, account: str) -> str | None:
        return self.values.get((service, account))

    def set_secret(self, service: str, account: str, secret: str) -> None:
        self.values[(service, account)] = secret

    def delete_secret(self, service: str, account: str) -> None:
        self.values.pop((service, account), None)


def test_provider_credentials_are_isolated_by_provider() -> None:
    store = FakeCredentialStore()
    credentials = CloudProviderCredentials(store)

    credentials.save(CloudProvider.YANDEX, "yandex-secret")
    credentials.save(CloudProvider.GIGACHAT, "giga-secret")
    credentials.save(CloudProvider.DEEPSEEK, "deepseek-secret")

    assert credentials.load(CloudProvider.YANDEX) == "yandex-secret"
    assert credentials.load(CloudProvider.GIGACHAT) == "giga-secret"
    assert credentials.load(CloudProvider.DEEPSEEK) == "deepseek-secret"
    assert all(key[0] == "AwaveSQ.CloudAI" for key in store.values)


def test_provider_credentials_delete_only_selected_provider() -> None:
    store = FakeCredentialStore()
    credentials = CloudProviderCredentials(store)
    credentials.save(CloudProvider.YANDEX, "one")
    credentials.save(CloudProvider.DEEPSEEK, "two")

    credentials.delete(CloudProvider.YANDEX)

    assert credentials.load(CloudProvider.YANDEX) is None
    assert credentials.load(CloudProvider.DEEPSEEK) == "two"


def test_provider_credentials_reject_invalid_values_and_types() -> None:
    credentials = CloudProviderCredentials(FakeCredentialStore())
    with pytest.raises(ValueError):
        credentials.save(CloudProvider.YANDEX, "  ")
    with pytest.raises(ValueError):
        credentials.save(CloudProvider.YANDEX, "x" * 2_561)
    with pytest.raises(TypeError):
        credentials.load("deepseek")  # type: ignore[arg-type]


@pytest.mark.skipif(sys.platform == "win32", reason="Non-Windows platform guard.")
def test_windows_credential_store_fails_closed_off_windows() -> None:
    with pytest.raises(RuntimeError, match="only on Windows"):
        WindowsCredentialStore()



@pytest.mark.skipif(sys.platform != "win32", reason="Windows Credential Manager integration test.")
def test_windows_credential_store_round_trip() -> None:
    store = WindowsCredentialStore()
    service = "AwaveSQ.CI.Test"
    account = "temporary-" + uuid.uuid4().hex
    try:
        assert store.get_secret(service, account) is None
        store.set_secret(service, account, "temporary-ci-secret")
        assert store.get_secret(service, account) == "temporary-ci-secret"
    finally:
        store.delete_secret(service, account)
