$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[System.Net.ServicePointManager]::SecurityProtocol = [System.Net.SecurityProtocolType]::Tls12
$Model = "qwen3:8b"
$StartupTimeoutSeconds = 180
$LogDirectory = Join-Path $env:LOCALAPPDATA "AwaveSQ\logs"
$LogPath = Join-Path $LogDirectory "agent-setup.log"
$StatusDirectory = Join-Path $env:LOCALAPPDATA "AwaveSQ"
$StatusPath = Join-Path $StatusDirectory "agent-status.json"
$ReadyPath = Join-Path $StatusDirectory "agent-ready.txt"
$InstallerUrl = "https://ollama.com/download/OllamaSetup.exe"
New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null

function Write-AgentStatus {
    param(
        [Parameter(Mandatory = $true)][string]$State,
        [Parameter(Mandatory = $true)][string]$Stage,
        [Parameter(Mandatory = $true)][string]$Message,
        [Nullable[int]]$Progress = $null
    )
    $status = [ordered]@{
        state = $State
        stage = $Stage
        message = $Message
        progress = if ($null -eq $Progress) { $null } else { [int]$Progress }
        updated_at = (Get-Date).ToUniversalTime().ToString("o")
    }
    $temporaryPath = "$StatusPath.tmp"
    $status | ConvertTo-Json -Compress | Set-Content -LiteralPath $temporaryPath -Encoding UTF8
    Move-Item -LiteralPath $temporaryPath -Destination $StatusPath -Force
}
function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Write-Host $line
    Add-Content -LiteralPath $LogPath -Value $line -Encoding UTF8
}
function Find-Ollama {
    $candidate = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    $command = Get-Command "ollama.exe" -ErrorAction SilentlyContinue
    if ($command -and $command.Source) { return $command.Source }
    return $null
}
function Assert-OllamaSignature {
    param([Parameter(Mandatory = $true)][string]$Executable)
    $signature = Get-AuthenticodeSignature -FilePath $Executable
    if ($signature.Status -ne [System.Management.Automation.SignatureStatus]::Valid) {
        throw "Ollama executable Authenticode signature is not valid."
    }
    if ($signature.SignerCertificate.Subject -notmatch "(^|, )O=Ollama Inc\.(,|$)") {
        throw "Ollama executable signer does not match the expected publisher."
    }
}
function Test-HttpsEndpoint {
    param(
        [Parameter(Mandatory = $true)][string]$Uri,
        [Parameter(Mandatory = $true)][string]$Purpose
    )
    $parsedUri = [Uri]$Uri
    $hostName = $parsedUri.DnsSafeHost
    try {
        $addresses = [System.Net.Dns]::GetHostAddresses($hostName)
        if (-not $addresses -or $addresses.Count -eq 0) {
            throw "DNS returned no addresses."
        }
        Write-Log ("DNS OK for {0}: {1}" -f $hostName, (($addresses | ForEach-Object { $_.IPAddressToString }) -join ", "))
    } catch {
        throw ("DNS lookup failed for {0} ({1}): {2}" -f $hostName, $Purpose, $_.Exception.Message)
    }

    try {
        $request = [System.Net.HttpWebRequest]::Create($Uri)
        $request.Method = "HEAD"
        $request.Timeout = 15000
        $request.ReadWriteTimeout = 15000
        $request.AllowAutoRedirect = $true
        $response = $request.GetResponse()
        try {
            Write-Log ("HTTPS OK for {0} ({1}): HTTP {2}" -f $hostName, $Purpose, [int]$response.StatusCode)
        } finally {
            $response.Close()
        }
    } catch [System.Net.WebException] {
        $response = $_.Exception.Response
        if ($null -ne $response) {
            try {
                Write-Log ("HTTPS reachable for {0} ({1}): HTTP {2}" -f $hostName, $Purpose, [int]$response.StatusCode)
            } finally {
                $response.Close()
            }
        } else {
            $detail = $_.Exception.Message
            if ($_.Exception.InnerException) {
                $detail += " Inner: " + $_.Exception.InnerException.Message
            }
            throw ("HTTPS/TLS request failed for {0} ({1}): {2}" -f $hostName, $Purpose, $detail)
        }
    }
}
function Install-Ollama {
    $downloadPath = Join-Path $env:TEMP ("OllamaSetup-" + [guid]::NewGuid().ToString("N") + ".exe")
    try {
        Write-AgentStatus -State "installing_ollama" -Stage "ollama" -Message "Загрузка установщика Ollama…"
        Write-Log "Downloading the official Ollama Windows installer."
        Invoke-WebRequest -Uri $InstallerUrl -OutFile $downloadPath -UseBasicParsing
        $signature = Get-AuthenticodeSignature -FilePath $downloadPath
        if ($signature.Status -ne [System.Management.Automation.SignatureStatus]::Valid) {
            throw "Ollama installer Authenticode signature is not valid."
        }
        if ($signature.SignerCertificate.Subject -notmatch "(^|, )O=Ollama Inc\.(,|$)") {
            throw "Ollama installer signer does not match the expected publisher."
        }
        Write-AgentStatus -State "installing_ollama" -Stage "ollama" -Message "Установка Ollama…"
        Write-Log "Installing Ollama for the current Windows user."
        $process = Start-Process -FilePath $downloadPath -ArgumentList "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART" -Wait -PassThru
        if ($process.ExitCode -ne 0) { throw "Ollama installer exited with code $($process.ExitCode)." }
    }
    finally {
        Remove-Item -LiteralPath $downloadPath -Force -ErrorAction SilentlyContinue
    }
}
function Wait-OllamaApi {
    param([string]$Executable, [int]$TimeoutSeconds)
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version" -Method Get -TimeoutSec 2
        return
    } catch { }
    Write-Log "Ollama API is not responding; starting a local Ollama server."
    Write-AgentStatus -State "starting_ollama" -Stage "ollama" -Message "Запуск локального сервера Ollama…"
    Start-Process -FilePath $Executable -ArgumentList "serve" -WindowStyle Hidden
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version" -Method Get -TimeoutSec 3
            return
        } catch { Start-Sleep -Seconds 2 }
    }
    throw "Ollama API did not become ready within $TimeoutSeconds seconds."
}
try {
    Remove-Item -LiteralPath $ReadyPath -Force -ErrorAction SilentlyContinue
    Write-AgentStatus -State "checking" -Stage "checking" -Message "Проверка локального AI-агента…"
    Write-Log "Preparing the AwaveSQ local AI agent ($Model)."
    $ollama = Find-Ollama
    if (-not $ollama) {
        Install-Ollama
        $ollama = Find-Ollama
    }
    if (-not $ollama) { throw "Ollama executable was not found after installation." }
    Assert-OllamaSignature -Executable $ollama
    Wait-OllamaApi -Executable $ollama -TimeoutSeconds $StartupTimeoutSeconds
    $existing = & $ollama list 2>&1
    if ($LASTEXITCODE -ne 0) { throw "Could not query the local Ollama model list." }
    if (($existing | Out-String) -match [regex]::Escape($Model)) {
        Write-Log "Model $Model is already present; no download is needed."
    } else {
        Write-AgentStatus -State "downloading_model" -Stage "model" -Message "Загрузка модели $Model…" -Progress 0
        Write-AgentStatus -State "checking_network" -Stage "network" -Message "Проверка доступа к реестру моделей Ollama…"
        Write-Log "Checking DNS and HTTPS access to the Ollama model registry."
        Test-HttpsEndpoint -Uri "https://registry.ollama.ai/" -Purpose "Ollama model registry"
        Write-Log "Downloading $Model. This may take several minutes and requires an internet connection."
        $attempt = 0
        $downloaded = $false
        while ($attempt -lt 3 -and -not $downloaded) {
            $attempt++
            $lastProgress = -1
            & $ollama pull $Model 2>&1 | ForEach-Object {
                $line = "$_"
                if ($line) {
                    Write-Log $line
                    if ($line -match '(?<!\d)(\d{1,3})%') {
                        $reportedProgress = [Math]::Min(100, [Math]::Max(0, [int]$Matches[1]))
                        if ($reportedProgress -ne $lastProgress) {
                            $lastProgress = $reportedProgress
                            Write-AgentStatus -State "downloading_model" -Stage "model" -Message "Загрузка модели $Model — $reportedProgress%" -Progress $reportedProgress
                        }
                    }
                }
            }
            if ($LASTEXITCODE -eq 0) { $downloaded = $true }
            else {
                Write-Log "Model download attempt $attempt failed. Ollama will resume partial downloads on retry."
                if ($attempt -lt 3) {
                    Write-AgentStatus -State "downloading_model" -Stage "model" -Message "Повтор загрузки модели $Model…" -Progress $null
                    Start-Sleep -Seconds 5
                }
            }
        }
        if (-not $downloaded) { throw "Model download did not complete after three attempts." }
        Write-Log "Model $Model downloaded successfully."
    }
    Set-Content -LiteralPath $ReadyPath -Value $Model -Encoding UTF8
    Write-AgentStatus -State "ready" -Stage "ready" -Message "Локальный AI-агент готов." -Progress 100
    Write-Log "Local AI agent setup is complete."
} catch {
    $failureMessage = $_.Exception.Message
    Write-AgentStatus -State "error" -Stage "error" -Message $failureMessage
    Write-Log ("Failure type: " + $_.Exception.GetType().FullName)
    if ($_.Exception.InnerException) {
        Write-Log ("Inner failure: " + $_.Exception.InnerException.Message)
    }
    Write-Log ("Automatic agent setup did not complete: " + $failureMessage)
    Write-Log "AwaveSQ remains installed. Use the Retry button in AwaveSQ or re-run install_local_agent.ps1; see the log for details."
    exit 0
}
