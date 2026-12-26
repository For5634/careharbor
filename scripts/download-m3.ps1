$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$dest = "target/coverage/m3"
$repo = "https://huggingface.co/BAAI/bge-m3/resolve/5617a9f61b028005a4858fdac845db406aefb181/onnx"
New-Item -ItemType Directory -Force $dest | Out-Null
$files = [ordered]@{"model.onnx"=724923; "Constant_7_attr__value"=65552; "tokenizer.json"=17082821; "model.onnx_data"=2266820608}
foreach($file in $files.Keys) {
    $path = Join-Path $dest $file
    if ((Test-Path $path) -and (Get-Item $path).Length -eq $files[$file]) { continue }
    Write-Output "Downloading $file"
    curl.exe -fsSL --retry 4 --connect-timeout 30 --max-time 14400 -C - -o $path "$repo/$file"
    if ($LASTEXITCODE -or (Get-Item $path).Length -ne $files[$file]) { throw "Failed to download $file" }
}
Write-Output "DOWNLOAD COMPLETE"
