param([switch]$CpuOnly, [switch]$SkipChat)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'Install uv from https://docs.astral.sh/uv/getting-started/installation/ and run setup again.' }
$env:UV_CACHE_DIR = Join-Path $projectRoot '.cache\uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $projectRoot '.local\python'
function Assert-Step { if ($LASTEXITCODE -ne 0) { throw "Setup step failed with exit code $LASTEXITCODE. Run this script again to resume." } }
uv python install 3.11
Assert-Step
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) { uv venv --python 3.11 .venv; Assert-Step }
$taskPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
$torchIndex = if ($CpuOnly) { 'https://download.pytorch.org/whl/cpu' } else { 'https://download.pytorch.org/whl/cu126' }
uv pip install --python $taskPython torch==2.8.0 --index-url $torchIndex
Assert-Step
uv pip install --python $taskPython -r requirements.txt -r requirements-verification.txt
Assert-Step
if (-not (Test-Path -LiteralPath 'dist\index.html')) {
  if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { throw 'Install Node.js 22 or newer to build the browser app.' }
  npm install --no-audit --no-fund
  Assert-Step
  npm run build
  Assert-Step
}
& $taskPython scripts/download_models.py
Assert-Step
& $taskPython scripts/verify_model.py
Assert-Step
if (-not $SkipChat) {
  if (Get-Command ollama -ErrorAction SilentlyContinue) {
    ollama pull qwen3-vl:4b
    Assert-Step
  } else { Write-Host 'Install Ollama from https://ollama.com/download, then run: ollama pull qwen3-vl:4b' }
}
Write-Host 'Setup complete. Run .\scripts\launch.ps1 and open http://127.0.0.1:8765'
