# E7 - tan cong thich nghi (target-aware) tren tap khoa. Chay tu thu muc goc du an:
#   powershell -ExecutionPolicy Bypass -File experiments\run_e7.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
function Run { param([string[]]$a) & python @a; if ($LASTEXITCODE -ne 0) { throw "loi: $a" } }
Run @("experiments\test_e7.py")
# 5 seed, moi chinh sach chinh, 2 vong (k=32, k2=8). Muon nhanh hon: them  --seeds 0 1 2
Run @("experiments\e7_adaptive.py")
Write-Host "XONG. Gui lai: results\e7\adaptive_eval.md va results\e7\adaptive_long.csv"
