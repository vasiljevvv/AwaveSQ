$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Model = "qwen3:8b"
$StartupTimeoutSeconds = 180
$LogDirectory = Join-Path $env:LOCALAPPDATA "AwaveSQ\logs"
$LogPath = Join-Path $LogDirectory "agent-setup.log"
$InstallerUrl = "https://ollama.com/download/OllamaSetup.exe"
New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null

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
function Install-Ollama {
    $downloadPath = Join-Path $env:TEMP ("OllamaSetup-" + [guid]::NewGuid().ToString("N") + ".exe")
    try {
        Write-Log "Downloading the official Ollama Windows installer."
        Invoke-WebRequest -Uri $InstallerUrl -OutFile $downloadPath -UseBasicParsing
        $signature = Get-AuthenticodeSignature -FilePath $downloadPath
        if ($signature.Status -ne [System.Management.Automation.SignatureStatus]::Valid) {
            throw "Ollama installer Authenticode signature is not valid."
        }
        if ($signature.SignerCertificate.Subject -notmatch "(^|, )O=Ollama Inc\.(,|$)") {
            throw "Ollama installer signer does not match the expected publisher."
        }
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
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version" -Method Get -TimeoutSec 3
            return
        } catch { Start-Sleep -Seconds 2 }
    }
    Write-Log "Ollama API is not responding; starting a local Ollama server."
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
        Write-Log "Downloading $Model. This may take several minutes and requires an internet connection."
        $attempt = 0
        $downloaded = $false
        while ($attempt -lt 3 -and -not $downloaded) {
            $attempt++
            & $ollama pull $Model
            if ($LASTEXITCODE -eq 0) { $downloaded = $true }
            else {
                Write-Log "Model download attempt $attempt failed. Ollama will resume partial downloads on retry."
                if ($attempt -lt 3) { Start-Sleep -Seconds 5 }
            }
        }
        if (-not $downloaded) { throw "Model download did not complete after three attempts." }
        Write-Log "Model $Model downloaded successfully."
    }
    $marker = Join-Path $env:LOCALAPPDATA "AwaveSQ\agent-ready.txt"
    Set-Content -LiteralPath $marker -Value $Model -Encoding UTF8
    Write-Log "Local AI agent setup is complete."
} catch {
    Write-Log ("Automatic agent setup did not complete: " + $_.Exception.Message)
    Write-Log "AwaveSQ remains installed. Re-run install_local_agent.ps1 to retry; see the log for details."
    exit 0
}
