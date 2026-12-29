# One-command launcher for RoadGuard AI (Windows PowerShell)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example. Add your free GEMINI_API_KEY from https://aistudio.google.com/app/apikey to enable Gemini Vision." -ForegroundColor Yellow
}

$env:PYTHONPATH = "$ProjectRoot\backend"
$env:DISABLE_SQLALCHEMY_CEXT = "1"
Write-Host "Starting RoadGuard AI at http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Write-Host "Swagger API docs: http://127.0.0.1:8000/docs" -ForegroundColor Gray
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload --app-dir "$ProjectRoot\backend"
