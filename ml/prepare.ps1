# Run from the repository root after downloading the official dataset.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot)
$rar = 'data/Concrete Crack Images for Classification.rar'
if (!(Test-Path $rar)) {
    tar.exe -xf data/source.zip -C data 'Concrete Crack Images for Classification.rar'
    if ($LASTEXITCODE) { throw 'Check the Mendeley ZIP download.' }
}
$expected = '08d7dc505a4f5a0330cee2fa2a1ae4b5b4f98bcffd0549b774caf7959bb1f02f'
if ((Get-FileHash $rar).Hash -ne $expected) { throw 'Archive does not match Mendeley v2.' }
New-Item -ItemType Directory -Force data/raw | Out-Null
& "$env:ProgramFiles\WinRAR\UnRAR.exe" x -idq -o- $rar 'data\raw\'
if ($LASTEXITCODE) { throw 'UnRAR extraction failed.' }
& .\.venv\Scripts\python.exe ml/src/explore.py
if ($LASTEXITCODE) { throw 'Dataset validation failed.' }
