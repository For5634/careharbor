$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
& ./scripts/download-m3.ps1
& .venv/Scripts/python.exe -u scripts/m3-replay.py
if ($LASTEXITCODE) { throw "M3 replay failed" }
