$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
python -m pip install --upgrade pip
python -m pip install -e ".[desktop,build]"
python -m PyInstaller --noconfirm --clean --windowed --name AwaveSQ --paths src --collect-all PySide6 src/awavesq/ui/launch_app.py
$iscc = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
if (-not $iscc) { throw "Inno Setup 6 compiler (ISCC.exe) is required. Install Inno Setup 6 and retry." }
& $iscc.Source (Join-Path $PSScriptRoot "AwaveSQ.iss")
if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed." }
Write-Host "Installer created in dist\installer."
