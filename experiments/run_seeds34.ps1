# Bo sung seed 3 va 4 cho E3, E4 (RACL), E5a (LOFO) va tap khoa -> tong 5 seed nhu E1-E2.
# Chay tu thu muc goc du an:  powershell -ExecutionPolicy Bypass -File experiments\run_seeds34.ps1
# Ngat giua chung: chay lai cung lenh, run_e3 tu tiep tuc tu checkpoint da luu.
$ErrorActionPreference = "Stop"
$NN = @("U0","U1","U3","U4","U5","U8","RACL","RACLnA","RACLnB","RACLnC",
        "U8-F1","U8-F2","U8-F3","U8-F4","U8-F5","U8-F6",
        "RACL-F1","RACL-F4","RACL-F5","RACL-F6")

# 1) CNN va XGBoost (nhanh), 2) DistilBERT (lau nhat)
python experiments\run_e3.py --models cnn  --seeds 3 4 --policies $NN
python experiments\run_e3.py --models xgb  --seeds 3 4 --policies U0 U1
python experiments\run_e3.py --models bert --seeds 3 4 --policies $NN

# 3) Phan tich lai voi 5 seed (cac script tu nhan moi file *_s0..s4)
python experiments\analyze_e3.py --metric auc
python experiments\analyze_e3.py --metric tpr1
python experiments\analyze_e5_lofo.py --metric auc
python experiments\e3_locked_eval.py
python experiments\make_figures.py
Write-Host "XONG. Gui lai: results\e3\e3_table_auc_adv_worst.md, e3_table_tpr1_adv_worst.md, e5_lofo_auc.md, locked_eval.md, results\figures\tables.tex"
