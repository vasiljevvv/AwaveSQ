"""Non-secret, typed preferences for cloud AI providers."""
from __future__ import annotations

from dataclasses import dataclass

from awavesq.application.ports.ai_model import CloudProvider


@dataclass(frozen=True, slots=True)
class CloudProviderPreferences:
    """Provider selection and model options; API credentials are never included."""

    selected_provider: CloudProvider | None = None
    yandex_folder_id: str = ""
    yandex_model_uri: str = ""
    gigachat_scope: str = "GIGACHAT_API_PERS"
    gigachat_model: str = "GigaChat-2"
    deepseek_model: str = "deepseek-flash"
    deepseek_thinking_enabled: bool = True

    def __post_init__(self) -> None:
        if self.selected_provider is not None and not isinstance(
            self.selected_provider, CloudProvider
        ):
            raise TypeError("selected_provider must be a CloudProvider or None.")
        for name in (
            "yandex_folder_id",
            "yandex_model_uri",
            "gigachat_scope",
            "gigachat_model",
            "deepseek_model",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) > 512:
                raise ValueError(f"{name} must be a string of at most 512 characters.")
        if self.gigachat_scope not in {
            "GIGACHAT_API_PERS",
            "GIGACHAT_API_B2B",
            "GIGACHAT_API_CORP",
        }:
            raise ValueError("Unsupported GigaChat API scope.")
        if not self.gigachat_model.strip() or not self.deepseek_model.strip():
            raise ValueError("Provider model identifiers must not be empty.")
        if not isinstance(self.deepseek_thinking_enabled, bool):
            raise TypeError("deepseek_thinking_enabled must be a boolean.")
