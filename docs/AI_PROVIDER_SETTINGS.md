# Cloud AI provider settings

The current standalone provider-settings window is a development UI component for Windows. It configures YandexGPT, GigaChat and DeepSeek without storing credentials in project files.

## Install

From the repository root in PowerShell:

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -e ".[desktop]"
    awavesq-ai-settings

The desktop extra installs PySide6 Essentials (QtCore, QtGui and QtWidgets), avoiding the larger optional Qt add-on packages. The numerical core and non-UI package do not require Qt.

## Configure a provider

1. Select the provider explicitly. The initial state is Not selected.
2. Enter the provider-specific model settings.
3. Paste the API key / authorization key into the masked credential field.
4. Select Save settings. Non-secret options are written to the per-user settings file; the secret is written to Windows Credential Manager.
5. Select Test connection to send a synthetic prompt and measure response latency.

The connection test does not send project files, measurements, microphone calibrations or notes. It is an explicit user action.

### YandexGPT

Set the Yandex Cloud folder ID and model URI for the AI Studio model you have access to. The folder ID and model URI are not inferred automatically.

### GigaChat

Choose the OAuth scope corresponding to the account / API package and the model identifier. The authorization key is stored in Windows Credential Manager.

### DeepSeek

Choose one of the model IDs currently supported by the adapter. Thinking mode applies to ordinary assistant turns. Tool-enabled turns intentionally use non-thinking mode until the application message contract supports preserving and replaying the provider reasoning state.

## Storage and privacy

- Non-secret settings: %APPDATA%\AwaveSQ\cloud-providers.json.
- API credentials: Windows Credential Manager, under service AwaveSQ.CloudAI, isolated by provider.
- The settings file contains no API key or OAuth token.
- Deleting a credential removes only the selected provider entry.
- No fallback to plaintext files, environment variables or project archives is provided.

## Current scope

This is a provider-configuration window, not yet the complete AwaveSQ desktop application. The selected provider and settings are persisted, and the connection check is wired. A Windows assistant composition root now reads the persisted provider choice and builds only that provider adapter. The complete main measurement UI and its conversation view are still under development. The current credential-store composition adapter is Windows-only; other operating systems need their own secure-store adapter.