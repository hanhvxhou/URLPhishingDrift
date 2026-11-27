"""Buoc 6 - Kiem tra ro ri du lieu (leakage audit) tren file da chia o buoc 5.

Chay sau s05:  python s06_audit_leakage.py
In bang PASS/FAIL va ghi data/processed/audit_<ten>.txt (dua vao phu luc bai bao).

Nhung gi duoc kiem tra:
  L1  Moi URL (url_norm) chi xuat hien mot lan trong toan bo du lieu (khong trung giua quy/nhom).
  L2  Khong co URL nao vua la phishing vua la benign.
  L3  Khong eTLD+1 nao vua o train/val vua o heldout/locked_heldout (domain-disjoint).
  L4  Khong host nao vua o train/val vua o heldout/locked_heldout.
  L5  val va heldout tach domain voi nhau.
  L6  Quy khoa chi chua locked_*; quy khac khong chua locked_*.
  L7  Ti le near-duplicate (cung khuon URL voi train o quy truoc/cung quy) tren tap danh gia
      - chi canh bao, khong FAIL: bao cao ket qua tren ca tap day du lan tap 'strict'.
  L8  Shortcut do dai: chenh lech trung vi do dai URL phishing/benign moi quy (ca 2 chieu).
  L9  Shortcut cau truc: AUC cua hoi quy logistic chi dung 7 dac trung hinh thuc (do dai, do
      sau path, chi-co-domain, www, https, query, .com). Cao = du lieu de doan ma khong can
      doc noi dung URL. Chi canh bao; bao cao gia tri nay trong bai nhu baseline bat buoc.
"""
from __future__ import annotations

import sys

import pandas as pd

import config
from common import get_logger

log = get_logger("s06_audit")
EVAL = {"heldout", "locked_heldout"}
SEEN = {"train", "val"}


FORMAL = ["loglen", "path_depth", "root", "www", "https", "query", "com"]


def formal_features(df: pd.DataFrame) -> pd.DataFrame:
    """7 dac trung hinh thuc khong noi gi ve noi dung URL - dung de do shortcut."""
    import numpy as np
    u = df["url_norm"].astype(str)
    return pd.DataFrame({
        "loglen": np.log1p(df["length"]), "path_depth": df["path_depth"],
        "root": ((df["path_depth"] == 0) & ~u.str.contains("?", regex=False)).astype(int),
        "www": df["host_ascii"].astype(str).str.startswith("www.").astype(int),
        "https": u.str.startswith("https").astype(int),
        "query": u.str.contains("?", regex=False).astype(int),
        "com": df["tld"].eq("com").astype(int)})


def shortcut_auc(df: pd.DataFrame):
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
    except ImportError:
        log.warning("Chua cai scikit-learn - bo qua L9")
        return None
    tr, te = df[df["split"] == "train"], df[df["split"] == "heldout"]
    if tr["label"].nunique() < 2 or te["label"].nunique() < 2:
        return None
    m = LogisticRegression(max_iter=2000).fit(formal_features(tr), tr["label"])
    return roc_auc_score(te["label"], m.predict_proba(formal_features(te))[:, 1])


def audit(name: str) -> bool:
    path = config.PROCESSED / f"{name}.csv.gz"
    if not path.exists():
        log.warning("Khong co %s - bo qua", path.name)
        return True
    df = pd.read_csv(path, low_memory=False)
    lines, ok_all = [f"AUDIT {name}: {len(df)} dong"], True

    def res(code, ok, msg, warn_only=False):
        nonlocal ok_all
        tag = "PASS" if ok else ("WARN" if warn_only else "FAIL")
        if not ok and not warn_only:
            ok_all = False
        lines.append(f"[{tag}] {code} {msg}")

    dup = df["url_norm"].duplicated().sum()
    res("L1", dup == 0, f"URL trung lap: {dup}")
    both = df.groupby("url_norm")["label"].nunique().gt(1).sum()
    res("L2", both == 0, f"URL mang ca 2 nhan: {both}")
    seen, ev = df[df["split"].isin(SEEN)], df[df["split"].isin(EVAL)]
    d = set(seen["etld1"]) & set(ev["etld1"])
    res("L3", not d, f"eTLD+1 chung giua train/val va tap danh gia: {len(d)} {sorted(d)[:5]}")
    h = set(seen["host_ascii"]) & set(ev["host_ascii"])
    res("L4", not h, f"host chung giua train/val va tap danh gia: {len(h)} {sorted(h)[:5]}")
    v = set(df.loc[df["split"] == "val", "etld1"]) & set(ev["etld1"])
    res("L5", not v, f"eTLD+1 chung giua val va tap danh gia: {len(v)}")
    lk = df["quarter"].isin(config.LOCKED_QUARTERS)
    bad = (lk & ~df["split"].str.startswith("locked")) | (~lk & df["split"].str.startswith("locked"))
    res("L6", bad.sum() == 0, f"dong sai nhom khoa: {int(bad.sum())}")

    # Chi tinh cho phishing: URL benign tu cung website hop le co khuon giong nhau la binh thuong.
    nd = (ev[ev["label"] == 1].groupby("split")["near_dup_train"].mean() * 100).round(1)
    worst = nd.max() if len(nd) else 0
    res("L7", worst < 10, "near-duplicate PHISHING tren tap danh gia (%): " +
        ", ".join(f"{s}={x}" for s, x in nd.items()) +
        " -> bao cao them ket qua tren tap strict (near_dup_train == False)", warn_only=True)

    med = df.groupby(["quarter", "label"])["length"].median().unstack()
    if {0, 1} <= set(med.columns):
        ratio = (med[1] / med[0]).round(2)
        res("L8", ratio.max() < 1.5 and ratio.min() > 1 / 1.5,
            f"ti le trung vi do dai phishing/benign theo quy: min {ratio.min()}, max {ratio.max()} "
            "(ngoai [0.67, 1.5] = nguy co shortcut do dai, ca hai chieu)", warn_only=True)
    auc = shortcut_auc(df)
    if auc is not None:
        res("L9", auc < 0.75, f"AUC cua mo hinh 'ngoc' (7 dac trung hinh thuc, train->heldout): "
            f"{auc:.3f} (>=0.75 = du lieu co shortcut cau truc; bao cao no nhu baseline bat buoc)",
            warn_only=True)

    text = "\n".join(lines)
    (config.PROCESSED / f"audit_{name}.txt").write_text(text, encoding="utf-8")
    log.info("\n%s", text)
    return ok_all


def main():
    ok = all([audit("main"), audit("jpcert")])
    log.info("KET LUAN: %s", "KHONG PHAT HIEN LEAKAGE CUNG" if ok else "CO LOI - xem dong FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
