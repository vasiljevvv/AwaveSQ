# Cloud AI provider settings

The provider-settings window is a PySide6 development UI component for Windows. It can be opened from the main AwaveSQ window or launched separately. It configures YandexGPT, GigaChat and DeepSeek without storing credentials in project files.

## Install

From the repository root in PowerShell:

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -e ".[desktop]"
    awavesq

To launch only the provider settings page, use `awavesq-ai-settings`.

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

The main AwaveSQ project shell supports creating empty projects, opening and saving `.awavesq` archives, and browsing measurement, DSP-profile and target-curve metadata. The provider-settings window and a text conversation page are available from the shell. The conversation page defaults to local Ollama inference at loopback and keeps history in memory only. Cloud mode requires explicit consent for every message and a configured selected provider. Project data is not appended automatically; the project-summary tool is available only to the local backend. The local adapter currently uses `qwen3:8b`; changing the model through application settings is not implemented. Project-aware cloud context, Advisor diff generation, and DSP write operations are not implemented. The current Windows assistant composition root uses Windows Credential Manager for cloud credentials; other operating systems need their own secure-store adapter. See [local model setup](LOCAL_MODEL.md).