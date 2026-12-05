$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
python -m pip install --upgrade pip
python -m pip install -e ".[desktop,build]"
$fontDir = Join-Path $root "src/awavesq/assets/fonts"
New-Item -ItemType Directory -Force -Path $fontDir | Out-Null
$fontBase = "https://raw.githubusercontent.com/google/fonts/ea38d571f5afd617cab890d5e86377c75ced3e99/ofl/notosans"
$fontPath = Join-Path $fontDir "NotoSans[wdth,wght].ttf"
curl.exe --fail --location --globoff "$fontBase/NotoSans[wdth,wght].ttf" --output $fontPath
if ($LASTEXITCODE -ne 0) { throw "Could not download Noto Sans font." }
Invoke-WebRequest -Uri "$fontBase/OFL.txt" -OutFile (Join-Path $fontDir "OFL.txt")
$fontFile = Get-Item -LiteralPath $fontPath
if ($fontFile.Length -lt 100000) { throw "Downloaded Noto Sans font is unexpectedly small: $($fontFile.Length) bytes." }
python -m PyInstaller --noconfirm --clean --windowed --name AwaveSQ --paths src --collect-all PySide6 --collect-all sounddevice --add-data "src/awavesq/assets/fonts;awavesq/assets/fonts" src/awavesq/ui/launch_app.py
python -m PyInstaller --noconfirm --windowed --name AwaveAlign --paths src --collect-all PySide6 --collect-all sounddevice --add-data "src/awavesq/assets/fonts;awavesq/assets/fonts" src/awavesq/ui/launch_alignment.py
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
