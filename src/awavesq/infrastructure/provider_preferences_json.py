"""Atomic JSON persistence for non-secret cloud provider preferences."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from awavesq.application.agent.provider_preferences import CloudProviderPreferences
from awavesq.application.ports.ai_model import CloudProvider


_SCHEMA_VERSION = 1
_MAX_SETTINGS_BYTES = 16_384
_KEYS = {
    "schema_version",
    "selected_provider",
    "yandex_folder_id",
    "yandex_model_uri",
    "gigachat_scope",
    "gigachat_model",
    "deepseek_model",
    "deepseek_thinking_enabled",
}


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Cloud provider settings contain duplicate keys.")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Unsupported JSON constant: {value}.")


def default_preferences_path() -> Path:
    """Return the per-user application settings path for the current OS."""
    if os.name == "nt":
        base = os.environ.get("APPDATA")
        if not base:
            raise RuntimeError("APPDATA is not available; supply an explicit settings path.")
        return Path(base) / "AwaveSQ" / "cloud-providers.json"
    base = os.environ.get("XDG_CONFIG_HOME")
    if base:
        return Path(base) / "awavesq" / "cloud-providers.json"
    return Path.home() / ".config" / "awavesq" / "cloud-providers.json"


class JsonCloudProviderPreferencesStore:
    """Store non-secret preferences separately from project archives and credentials."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path is not None else default_preferences_path()

    def load(self) -> CloudProviderPreferences:
        try:
            with self._path.open("rb") as stream:
                raw_bytes = stream.read(_MAX_SETTINGS_BYTES + 1)
        except FileNotFoundError:
            return CloudProviderPreferences()
        if len(raw_bytes) > _MAX_SETTINGS_BYTES:
            raise ValueError("Cloud provider settings file exceeds the size limit.")
        try:
            raw = raw_bytes.decode("utf-8")
            data: Any = json.loads(
                raw,
                object_pairs_hook=_unique_object,
                parse_constant=_reject_json_constant,
            )
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            raise ValueError("Cloud provider settings file is invalid JSON.") from exc
        if not isinstance(data, dict) or set(data) != _KEYS:
            raise ValueError("Cloud provider settings have an unsupported structure.")
        version = data["schema_version"]
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version != _SCHEMA_VERSION
        ):
            raise ValueError("Unsupported cloud provider settings schema version.")
        selected = data["selected_provider"]
        try:
            provider = None if selected is None else CloudProvider(selected)
            return CloudProviderPreferences(
                selected_provider=provider,
                yandex_folder_id=data["yandex_folder_id"],
                yandex_model_uri=data["yandex_model_uri"],
                gigachat_scope=data["gigachat_scope"],
                gigachat_model=data["gigachat_model"],
                deepseek_model=data["deepseek_model"],
                deepseek_thinking_enabled=data["deepseek_thinking_enabled"],
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("Cloud provider settings contain invalid values.") from exc

    def save(self, preferences: CloudProviderPreferences) -> None:
        if not isinstance(preferences, CloudProviderPreferences):
            raise TypeError("preferences must be CloudProviderPreferences.")
        data = {
            "schema_version": _SCHEMA_VERSION,
            "selected_provider": (
                preferences.selected_provider.value
                if preferences.selected_provider is not None
                else None
            ),
            "yandex_folder_id": preferences.yandex_folder_id,
            "yandex_model_uri": preferences.yandex_model_uri,
            "gigachat_scope": preferences.gigachat_scope,
            "gigachat_model": preferences.gigachat_model,
            "deepseek_model": preferences.deepseek_model,
            "deepseek_thinking_enabled": preferences.deepseek_thinking_enabled,
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{self._path.name}.", suffix=".tmp", dir=self._path.parent
        )
        temporary = Path(temporary_name)
        try:
            if os.name != "nt":
                os.chmod(temporary, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self._path)
            if os.name != "nt":
                os.chmod(self._path, 0o600)
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            temporary.unlink(missing_ok=True)
            raise
