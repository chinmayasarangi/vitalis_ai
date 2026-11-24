# Builds the UI and packs everything the Raspberry Pi needs into vitalis-pi.tar.gz (no secrets: config/.env, session key, venv and
# raw datasets are left out).   Usage (from anywhere):  .\deployment\pack-for-pi.ps1
# Then:  scp vitalis-pi.tar.gz hackteam@hackteam.local:~   and on the Pi:  mkdir -p ~/vitalis-ai && tar xzf vitalis-pi.tar.gz -C ~/vitalis-ai && bash ~/vitalis-ai/deployment/pi/install.sh
$root = Split-Path -Parent $PSScriptRoot
Push-Location (Join-Path $root "src\frontend")
if (-not (Test-Path node_modules)) { npm install }
npm run build
if ($LASTEXITCODE -ne 0) { Pop-Location; Write-Error "UI build failed"; exit 1 }
Pop-Location

if (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue) {
    Write-Warning "A backend is running on :8000 - stop it first so the SQLite files are packed in a consistent state."
}
$out = Join-Path $root "vitalis-pi.tar.gz"
Push-Location $root
tar -czf $out `
    --exclude=".venv" --exclude="node_modules" --exclude="__pycache__" --exclude=".pytest_cache" --exclude="logs" `
    --exclude="config/.env" --exclude="config/tls" --exclude="data/session.key" --exclude="data/datasets" `
    --exclude="data/patients.sqlite-wal" --exclude="data/patients.sqlite-shm" --exclude="vitalis-pi.tar.gz" --exclude="docs/test-evidence" `
    .
Pop-Location
"{0}  ({1:N0} MB)" -f $out, ((Get-Item $out).Length / 1MB)
