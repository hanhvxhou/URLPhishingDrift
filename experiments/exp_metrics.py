"""Chi so danh gia. Moi nguong deu chon tren VAL cua chinh lan chay do (khong nhin test)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score


def thr_at_fpr(val_y, val_s, fpr):
    """Nguong = phan vi (1-fpr) cua diem benign tren val; du doan phishing neu diem > nguong."""
    neg = np.sort(val_s[val_y == 0])
    if len(neg) == 0:
        return 0.5
    k = int(np.ceil((1 - fpr) * len(neg))) - 1
    return float(neg[min(max(k, 0), len(neg) - 1)])


def thr_best_f1(val_y, val_s):
    """Nguong toi da F1 tren val (dung cho F1/MCC bao cao)."""
    order = np.argsort(-val_s)
    s, y = val_s[order], val_y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    P = max(1, y.sum())
    f1 = 2 * tp / (tp + fp + P)
    last = np.r_[s[1:] != s[:-1], True]         # chi xet vi tri cuoi moi muc diem bang nhau
    i = int(np.argmax(np.where(last, f1, -1)))
    return float(s[i]) - 1e-12


def evaluate(y, s, thresholds: dict) -> dict:
    """thresholds: {'fpr0.001': t, 'fpr0.01': t, 'f1': t}."""
    out = {"n": len(y), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum())}
    both = 0 < y.sum() < len(y)
    out["auc"] = roc_auc_score(y, s) if both else np.nan
    out["ap"] = average_precision_score(y, s) if both else np.nan
    for k, t in thresholds.items():
        pred = s > t
        if k.startswith("fpr"):
            tag = k[3:]
            out[f"tpr@{tag}"] = pred[y == 1].mean() if y.sum() else np.nan
            out[f"fpr_real@{tag}"] = pred[y == 0].mean() if (1 - y).sum() else np.nan
        else:
            out["f1"] = f1_score(y, pred, zero_division=0)
            out["mcc"] = matthews_corrcoef(y, pred) if both else np.nan
    return out


def aut(values):
    """Area Under Time (TESSERACT): trung binh hinh thang tren cac ky test lien tiep, trong [0,1]."""
    v = np.asarray([x for x in values if not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return np.nan
    if len(v) == 1:
        return float(v[0])
    return float(np.sum((v[1:] + v[:-1]) / 2) / (len(v) - 1))
