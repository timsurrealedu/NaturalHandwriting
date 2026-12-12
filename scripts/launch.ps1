param([switch]$Lan, [int]$Port = 8765)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$taskPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) {
  if (Get-Command python -ErrorAction SilentlyContinue) { $taskPython = 'python' }
  else { throw 'Run scripts\setup.ps1 first to install the Python runtime.' }
}
if (-not (Test-Path -LiteralPath 'dist\index.html')) { throw 'Run npm run build or scripts\setup.ps1 first.' }
$serverArguments = @('-m', 'backend.server', '--port', "$Port")
if ($Lan) { $serverArguments += '--lan' }
Write-Host "Open http://127.0.0.1:$Port in your browser. Press Ctrl+C to stop."
if ($Lan) { Write-Host 'On your tablet, use the computer local IP address and the pairing code from Setup & pairing.' }
& $taskPython @serverArguments
