# E8 - nguong oracle tren tap khoa + chi phi cap nhat. Chay tu thu muc goc du an:
#   powershell -ExecutionPolicy Bypass -File experiments\run_e8.ps1
# (A) oracle: vai phut. (B) chi phi: chay lai 3 buoc cap nhat dau cho moi chinh sach, seed 0,
#     vao thu muc RIENG results\e8_cost (khong dung den results\e3) - khoang 1-2 gio voi DistilBERT.
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
function Run { param([string[]]$a) & python @a; if ($LASTEXITCODE -ne 0) { throw "loi: $a" } }

Run @("experiments\test_e8.py")

# (A) nguong val vs nguong oracle (dung 1% FPR tren benign tap khoa), toc do suy luan
Run @("experiments\e8_oracle_cost.py", "oracle")

# (B) do chi phi: W0 lay tu results\e3\ckpt (khong train lai W0)
Run @("experiments\run_e3.py", "--out", "results\e8_cost", "--init-from", "results\e3\ckpt",
      "--models", "xgb", "--policies", "U1", "--seeds", "0", "--stop-after", "3")
Run @("experiments\run_e3.py", "--out", "results\e8_cost", "--init-from", "results\e3\ckpt",
      "--models", "cnn", "bert", "--policies", "U1", "U3", "U4", "U5", "U8", "RACL",
      "--seeds", "0", "--stop-after", "3")
Run @("experiments\e8_oracle_cost.py", "cost")

Write-Host "XONG. Gui lai: results\e8\oracle_eval.md, results\e8\inference.md, results\e8\cost.md"
Write-Host "va (neu tien) thong tin GPU/CPU cua may chay."
