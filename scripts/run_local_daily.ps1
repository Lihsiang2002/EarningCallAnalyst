# 本機每日自動收集腳本（由 Windows 工作排程器呼叫，從本機白名單 IP 打 OpenAI 並直接寫入雲端 Supabase）
# 前置條件：請先於 earnings_radar\.env 填入雲端 DATABASE_URL（Supabase Session Pooler 字串）
# Windows PowerShell 5.1 搭配 2>&1 時不可設 Stop，否則第三方套件（如 yfinance）印一行 stderr 警告就會誤中止 Python
$ErrorActionPreference = "Continue"

$AppRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path (Split-Path -Parent $AppRoot) ".venv\Scripts\python.exe"
$LogDir = Join-Path $AppRoot "data"
$LogFile = Join-Path $LogDir "daily_ingest.log"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path $LogFile -Value "`n========== [$ts] Start local daily_ingest ==========" -Encoding UTF8

Push-Location $AppRoot
try {
    & $PythonExe -X utf8 -m scripts.daily_ingest --provider alpha_vantage --max-fetch 24 2>&1 |
        Tee-Object -FilePath $LogFile -Append
} finally {
    Pop-Location
}
