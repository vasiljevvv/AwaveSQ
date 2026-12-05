from __future__ import annotations

import json

import pytest

from awavesq.application.agent.provider_preferences import CloudProviderPreferences
from awavesq.application.ports.ai_model import CloudProvider
from awavesq.infrastructure.provider_preferences_json import (
    JsonCloudProviderPreferencesStore,
)


def test_missing_preferences_return_unselected_defaults(tmp_path) -> None:
    store = JsonCloudProviderPreferencesStore(tmp_path / "settings.json")
    assert store.load() == CloudProviderPreferences()
    assert store.load().selected_provider is None


@pytest.mark.parametrize(
    "provider",
    [CloudProvider.YANDEX, CloudProvider.GIGACHAT, CloudProvider.DEEPSEEK],
)
def test_preferences_round_trip_all_provider_choices(tmp_path, provider) -> None:
    path = tmp_path / "settings.json"
    store = JsonCloudProviderPreferencesStore(path)
    preferences = CloudProviderPreferences(
        selected_provider=provider,
        yandex_folder_id="folder-123",
        yandex_model_uri="gpt://folder-123/yandexgpt/latest",
        gigachat_scope="GIGACHAT_API_B2B",
        gigachat_model="GigaChat-2",
        deepseek_model="deepseek-v4-pro",
        deepseek_thinking_enabled=False,
    )

    store.save(preferences)

    assert store.load() == preferences
    assert "api_key" not in path.read_text(encoding="utf-8").lower()
    if __import__("os").name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600


def test_preferences_reject_unknown_keys_and_schema_versions(tmp_path) -> None:
    path = tmp_path / "settings.json"
    store = JsonCloudProviderPreferencesStore(path)
    store.save(CloudProviderPreferences())
    data = json.loads(path.read_text(encoding="utf-8"))
    data["unexpected"] = "value"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported structure"):
        store.load()

    data.pop("unexpected")
    data["schema_version"] = 2
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="schema version"):
        store.load()

    data["schema_version"] = 1.0
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="schema version"):
        store.load()


def test_preferences_reject_invalid_provider_and_wrong_types(tmp_path) -> None:
    path = tmp_path / "settings.json"
    store = JsonCloudProviderPreferencesStore(path)
    store.save(CloudProviderPreferences())
    data = json.loads(path.read_text(encoding="utf-8"))
    data["selected_provider"] = "untrusted-provider"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid values"):
        store.load()

    with pytest.raises(ValueError, match="yandex_folder_id"):
        CloudProviderPreferences(yandex_folder_id=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="deepseek_thinking_enabled"):
        CloudProviderPreferences(deepseek_thinking_enabled=1)  # type: ignore[arg-type]


def test_preferences_are_written_atomically_without_secret_fields(tmp_path) -> None:
    path = tmp_path / "settings.json"
    store = JsonCloudProviderPreferencesStore(path)
    store.save(
        CloudProviderPreferences(
            selected_provider=CloudProvider.DEEPSEEK,
            deepseek_model="deepseek-flash",
        )
    )
    content = path.read_text(encoding="utf-8")
    assert "secret" not in content.lower()
    assert not list(tmp_path.glob("*.tmp"))


def test_preferences_reject_oversized_and_duplicate_key_files(tmp_path) -> None:
    path = tmp_path / "settings.json"
    store = JsonCloudProviderPreferencesStore(path)
    path.write_text(" " * 16_385, encoding="utf-8")
    with pytest.raises(ValueError, match="size limit"):
        store.load()

    path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        store.load()
