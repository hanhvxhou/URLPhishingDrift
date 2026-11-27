# E6 - Hai kiem chung bo sung cho phan bien: (a) nguon phishing thu hai OpenPhish, (b) tan cong manh hon.
# Chay tu thu muc goc du an:  powershell -ExecutionPolicy Bypass -File experiments\run_e6.ps1
# Ngat giua chung: chay lai cung lenh (run_e3 tu tiep tuc tu checkpoint; tap da sinh duoc dung lai).
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
function Run { python @args; if ($LASTEXITCODE -ne 0) { Write-Host "LOI o buoc: python $args" -ForegroundColor Red; exit 1 } }
$D = "data\processed"

# 0) Kiem tra nhanh tren du lieu gia (~10-20 phut CPU). Phai in: TAT CA KIEM TRA E6 DEU DAT
Run experiments\test_e6.py

# 1) Nguon ngoai OpenPhish 2024Q4-2026Q3 (clone feed cong khai tren GitHub, can git) + tap doi khang cua no
Run experiments\e6_build_external.py

# 2) Tap doi khang MANH cho 25 ky phat trien: cung seed voi tap chinh, k=32, surrogate lexical + CNN-BiLSTM
Run experiments\e3_gen_adv.py --k 32 --surrogate ens --tag strong

# 3) Danh gia mo hinh CUOI cua E3 (khong train lai): tap khoa voi tan cong manh + OpenPhish (nhanh)
Run experiments\e6_eval_final.py

# 4) Chay lai cac chinh sach chinh, cham them tap manh va OpenPhish o MOI buoc (de do quen tren 2 kiem chung)
#    3 seed; dung lai mo hinh W0 cua E3. CNN va XGBoost truoc, DistilBERT sau (lau nhat).
$EXTRA = @("adv_strong=$D\adv_jpcert_strong.csv.gz", "ext=$D\ext_openphish.csv.gz", "ext_adv=$D\adv_ext_openphish.csv.gz")
Run experiments\run_e3.py --out results\e6 --init-from results\e3\ckpt --seeds 0 1 2 --models cnn --policies U0 U1 U3 U4 U5 U8 RACL --extra $EXTRA
Run experiments\run_e3.py --out results\e6 --init-from results\e3\ckpt --seeds 0 1 2 --models xgb --policies U0 U1 --extra $EXTRA
Run experiments\run_e3.py --out results\e6 --init-from results\e3\ckpt --seeds 0 1 2 --models bert --policies U0 U1 U3 U4 U5 U8 RACL --extra $EXTRA

# 5) Phan tich: tap chinh (doi chieu), tap manh, OpenPhish
Run experiments\analyze_e3.py --out results\e6
Run experiments\analyze_e3.py --out results\e6 --adv-set adv_strong
Run experiments\analyze_e3.py --out results\e6 --clean-set ext --adv-set ext_adv
Write-Host "XONG. Gui lai: results\e6\final_eval.md, $D\ext_openphish_stats.csv, $D\adv_jpcert_strong_stats.csv,"
Write-Host "  results\e6\e3_table_auc_adv_worst.md, e3_table_auc_adv_strong_worst.md, e3_table_auc_ext_adv_worst_ext.md"
Write-Host "  va 3 file e3_ci_*.md tuong ung."
