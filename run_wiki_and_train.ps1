# Craftclue — Fast RTX 5050 GPU Training Launcher
# Run in PowerShell from the Craftclue repository root:
#   Set-ExecutionPolicy -Scope Process Bypass; .\run_wiki_and_train.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "`n=== 1. Checking RAM / Windows Pagefile ===" -ForegroundColor Cyan
$os = Get-CimInstance Win32_OperatingSystem
$freeVirtMB = [math]::Round($os.FreeVirtualMemory / 1024)
$totalVirtMB = [math]::Round($os.TotalVirtualMemorySize / 1024)
$totalPhysMB = [math]::Round($os.TotalVisibleMemorySize / 1024)
Write-Host "Physical RAM: ${totalPhysMB} MB | Commit Limit: ${totalVirtMB} MB | Free Virtual: ${freeVirtMB} MB"

if ($freeVirtMB -lt 2500) {
    Write-Host "`n[ACTION NEEDED] Windows paging file is disabled/full (${freeVirtMB} MB free virtual memory)." -ForegroundColor Yellow
    Write-Host "Enable System Managed pagefile (one time, takes 30s) so PyTorch CUDA can install and run cleanly:" -ForegroundColor Yellow
    Write-Host "  1. Win+R -> sysdm.cpl -> Advanced -> Performance Settings -> Advanced -> Virtual memory Change" -ForegroundColor Yellow
    Write-Host "  2. Check 'Automatically manage paging file size for all drives' -> OK -> Restart PC" -ForegroundColor Yellow
    Write-Host "  3. Re-run: Set-ExecutionPolicy -Scope Process Bypass; .\run_wiki_and_train.ps1`n" -ForegroundColor Yellow
    exit 1
}

Write-Host "`n=== 2. Setting Up Clean Python 3.11 Virtual Environment (.venv) ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    uv venv .venv --python 3.11
}
$PY = (Resolve-Path ".venv\Scripts\python.exe").Path

Write-Host "`n=== 3. Installing PyTorch cu128 (RTX 5050 Blackwell sm_120) ===" -ForegroundColor Cyan
uv pip install --python $PY torch --index-url https://download.pytorch.org/whl/cu128

Write-Host "`n=== 4. Verifying RTX 5050 CUDA GPU ===" -ForegroundColor Cyan
& $PY -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

Write-Host "`n=== 5. Training TokenleNet on 70,075 Verified Clues (RTX 5050 bf16 AMP + TF32) ===" -ForegroundColor Cyan
if (-not (Test-Path "gpu_pipeline\data\vocab.json")) {
    & $PY gpu_pipeline\dataset_builder.py --merge-jsonl gpu_pipeline\data\massive_all.jsonl
}
& $PY gpu_pipeline\train_gpu.py --epochs 25 --batch-size 256 --lr 2.5e-3

Write-Host "`n=== 6. Launching Craftclue Connected to Trained GPU Model ===" -ForegroundColor Green
Write-Host "Open http://127.0.0.1:8000 in your browser!" -ForegroundColor Green
& $PY server.py
