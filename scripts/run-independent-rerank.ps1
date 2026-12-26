param([Parameter(Mandatory)][string]$Python)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$dir = "target/independent/models/bge-reranker-base"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$repo = "https://huggingface.co/BAAI/bge-reranker-base/resolve/2cfc18c9415c912f9d8155881c133215df768a70"
foreach ($entry in @("config.json","tokenizer.json","model.safetensors")) {
    $path = Join-Path $dir $entry
    if ($entry -eq "model.safetensors" -and (Test-Path $path) -and (Get-Item $path).Length -eq 1112206140) { continue }
    if ($entry -ne "model.safetensors" -and (Test-Path $path)) {
        Get-Content -Raw -Encoding UTF8 $path | ConvertFrom-Json -AsHashtable | Out-Null
        continue
    }
    Write-Output "Downloading $entry"
    curl.exe -fsSL --retry 3 --connect-timeout 25 --max-time 7200 -C - -o $path "$repo/$entry"
    if ($LASTEXITCODE) { throw "Download failed ($LASTEXITCODE)" }
}
& $Python scripts/independent-rerank.py
if ($LASTEXITCODE) { throw "Evaluation failed ($LASTEXITCODE)" }
