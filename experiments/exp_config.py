"""Cau hinh thi nghiem E1/E2 (mo hinh KHONG cap nhat - U0)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "jpcert.csv.gz"
RESULTS = ROOT / "results" / "e1_e2"

W0 = ["2020Q1", "2020Q2"]            # cua so train ban dau cua giao thuc thoi gian (P2)
LOCKED = ["2026Q2", "2026Q3"]        # tap khoa: chi mo khi chay cuoi (--include-locked)
SEEDS = [0, 1, 2]
FPRS = [0.001, 0.01]                 # TPR bao cao tai FPR 0,1% va 1% (nguong chon tren val)
P0_FRACS = (0.7, 0.1, 0.2)           # chia ngau nhien (P0): train / val / test

MODELS = {
    # Baseline bat buoc: 7 dac trung hinh thuc (do shortcut cau truc)
    "formal7": {},
    # XGBoost tren dac trung lexical thu cong
    "xgb": dict(n_estimators=800, max_depth=8, learning_rate=0.08, subsample=0.8,
                colsample_bytree=0.8, min_child_weight=2, early_stopping_rounds=50),
    # CNN-BiLSTM muc ky tu
    "cnn": dict(max_len=200, emb=64, conv=128, kernels=(3, 5, 7), lstm=128, dropout=0.3,
                epochs=6, batch=512, lr=1e-3),
    # DistilBERT fine-tune tren chuoi URL
    "bert": dict(name="distilbert-base-uncased", max_len=128, epochs=2, batch=64, lr=3e-5,
                 warmup=0.06, weight_decay=0.01, eval_batch=512),
}

# ----------------------------------------------------------------------------- E3 (hoc lien tuc)
E3 = {
    # chinh sach cho tung mo hinh (cay chi U0-U1 theo giao thuc)
    "policies": {"xgb": ["U0", "U1"],
                 "cnn": ["U0", "U1", "U3", "U4", "U5", "U8"],
                 "bert": ["U0", "U1", "U3", "U4", "U5", "U8"]},
    # fine-tune tiep (U3, U4, U5, U8): so epoch va learning rate moi buoc
    "ft": {"cnn": dict(epochs=2, lr=5e-4), "bert": dict(epochs=1, lr=2e-5)},
    "buffer": 5000,                       # U4: buffer can bang lop (tong so URL)
    "ewc_lambda": {"cnn": 0.01, "bert": 0.1},   # U5: Fisher chuan hoa trung binh = 1
    "ewc_gamma": 0.9, "fisher_n": 2000,
    "adv_ratio": 1.0,                     # U8: so bien the doi khang / URL phishing moi
    # RACL-URL: tong buffer = 5000 nhu U4 (2500 sach can bang lop + 2500 bien the doi khang)
    "racl": dict(clean_buffer=2500, adv_buffer=2500, noise_ratio=0.5, noise_edits=(1, 3),
                 lambda_d=1.0, distill_n=4000),
}
