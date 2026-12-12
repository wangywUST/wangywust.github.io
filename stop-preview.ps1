# ============================================================
#  stop-preview.ps1 —— 停止本地预览服务器
#  用法: .\stop-preview.ps1          (默认关 4000 端口)
#        .\stop-preview.ps1 -Port 5000
# ============================================================
param([int]$Port = 4000)

$conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if (-not $conns) {
    Write-Host "No preview server running on port $Port - nothing to stop."
    exit 0
}

$pids = $conns | Select-Object -ExpandProperty OwningProcess -Unique
foreach ($p in $pids) {
    $name = (Get-Process -Id $p -ErrorAction SilentlyContinue).ProcessName
    Write-Host "Stopping PID $p ($name) on port $Port ..."
    Stop-Process -Id $p -Force -ErrorAction SilentlyContinue
}

Start-Sleep -Milliseconds 800
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "Failed to stop the server." -ForegroundColor Red
    exit 1
}
Write-Host "Done. Port $Port is free." -ForegroundColor Green