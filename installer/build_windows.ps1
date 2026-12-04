$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
python -m pip install --upgrade pip
python -m pip install -e ".[desktop,build]"
python -m PyInstaller --noconfirm --clean --windowed --name AwaveSQ --paths src --collect-all PySide6 --collect-all sounddevice src/awavesq/ui/launch_app.py
$iscc = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
if ($iscc) {
    $compiler = $iscc.Source
} else {
    $candidates = @(
        (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"),
        (Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe")
    )
    $compiler = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
}
if (-not $compiler) { throw "Inno Setup 6 compiler (ISCC.exe) is required. Install Inno Setup 6 and retry." }
& $compiler (Join-Path $PSScriptRoot "AwaveSQ.iss")
if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed." }
Write-Host "Installer created in dist\installer."
