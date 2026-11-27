"""Chan doan E2 (cac kiem tra C3-C6 trong tab 'Ket qua E1-E2').

  python experiments\\diagnose_e2.py
  python experiments\\diagnose_e2.py --out results\\e1_e2_w0full     (neu chay do nhay W0)

Dau ra (trong --out):
  diag_quarters.csv   thanh phan du lieu tung quy: so mau, so eTLD+1, ti le URL goc, TLD chiem uu the
  diag_models.csv     moi (model, quy): TPR@1%, FPR thuc te, AUC thuong va AUC can bang theo domain,
                      trung vi diem benign/phish, va ket luan phia drift (benign / phishing / ca hai)
  diag_drift_ci.csv   hieu TPR@1% va AUC giua test in-time (W0) va tuong lai, CI 95% bootstrap
  diag_strata.csv     (C7) chi so theo tang root (chi co host) / path cho tung (model, quy)
  diag_strata_summary.csv  (C7) TPR@1% tuong lai: tho, tung tang, va CHUAN HOA ve ti le root/path cua W0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_config as C          # noqa: E402
import exp_metrics as X         # noqa: E402

FPR = 0.01


def composition(df: pd.DataFrame) -> pd.DataFrame:
    nl = df[~df["quarter"].isin(C.LOCKED)]
    rows = []
    for q, g in nl.groupby("quarter"):
        r = {"quarter": q}
        for lab, name in ((0, "benign"), (1, "phish")):
            h = g[g["label"] == lab]
            r[f"n_{name}"] = len(h)
            r[f"etld1_{name}"] = h["etld1"].nunique()
            r[f"root_share_{name}"] = round(float((h["path_depth"] == 0).mean()), 3) if len(h) else np.nan
            tld = h["tld"].value_counts(normalize=True)
            r[f"top_tld_{name}"] = f"{tld.index[0]}:{tld.iloc[0]:.2f}" if len(tld) else ""
            r[f"mean_len_{name}"] = round(float(h["length"].mean()), 1) if len(h) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def domain_weights(d: pd.DataFrame) -> np.ndarray:
    """Moi eTLD+1 (trong cung nhan, cung quy) co tong trong so = 1 -> khu anh huong domain lap lai."""
    cnt = d.groupby(["quarter", "label", "etld1"])["etld1"].transform("size").to_numpy()
    return 1.0 / cnt


def per_model(scores: dict, etld: pd.Series) -> pd.DataFrame:
    rows = []
    for (model, seed), d in scores.items():
        val = d[d["set"] == "val"]
        thr = X.thr_at_fpr(val["label"].to_numpy(), val["score"].to_numpy(), FPR)
        t = d[d["set"] != "val"].copy()
        t["etld1"] = etld.loc[t["row_id"]].to_numpy()
        t["w"] = domain_weights(t)
        for s, g in t.groupby("set"):
            y, sc, w = g["label"].to_numpy(), g["score"].to_numpy(), g["w"].to_numpy()
            both = 0 < y.sum() < len(y)
            rows.append({
                "model": model, "seed": seed, "set": s,
                "tpr1": (sc[y == 1] > thr).mean() if y.sum() else np.nan,
                "fpr1_real": (sc[y == 0] > thr).mean() if (1 - y).sum() else np.nan,
                "auc": roc_auc_score(y, sc) if both else np.nan,
                "auc_dombal": roc_auc_score(y, sc, sample_weight=w) if both else np.nan,
                "med_benign": float(np.median(sc[y == 0])) if (1 - y).sum() else np.nan,
                "med_phish": float(np.median(sc[y == 1])) if y.sum() else np.nan})
    R = pd.DataFrame(rows).groupby(["model", "set"]).mean(numeric_only=True).drop(columns="seed")
    R = R.reset_index()
    # Ket luan phia drift so voi test in-time cua chinh mo hinh
    out = []
    for m, g in R.groupby("model"):
        ref = g[g["set"] == "W0"].iloc[0]
        g = g.copy()
        benign_side = g["fpr1_real"] > 2 * FPR
        phish_side = g["tpr1"] < ref["tpr1"] - 0.10
        g["drift_side"] = np.select([benign_side & phish_side, benign_side, phish_side],
                                    ["ca hai", "benign", "phishing"], "-")
        g.loc[g["set"] == "W0", "drift_side"] = "(tham chieu)"
        out.append(g)
    R = pd.concat(out)
    R["order"] = R["set"].map(lambda s: "0000" if s == "W0" else s)
    return R.sort_values(["model", "order"]).drop(columns="order").round(4)


def drift_ci(scores: dict, B: int, rng) -> pd.DataFrame:
    rows = []
    for model in sorted({m for m, _ in scores}):
        diffs_t, diffs_a, base = [], [], []
        for (m, seed), d in scores.items():
            if m != model:
                continue
            val = d[d["set"] == "val"]
            thr = X.thr_at_fpr(val["label"].to_numpy(), val["score"].to_numpy(), FPR)
            w0 = d[d["set"] == "W0"]
            fut = d[(d["set"] != "val") & (d["set"] != "W0") & ~d["set"].isin(C.LOCKED)]
            for part in (w0, fut):
                part.attrs["y"], part.attrs["s"] = part["label"].to_numpy(), part["score"].to_numpy()

            def stat(y, s):
                return (s[y == 1] > thr).mean(), roc_auc_score(y, s)
            t0, a0 = stat(w0.attrs["y"], w0.attrs["s"])
            t1, a1 = stat(fut.attrs["y"], fut.attrs["s"])
            base.append((t1 - t0, a1 - a0))
            for _ in range(B // max(1, len({k for k in scores if k[0] == model}))):
                i0 = rng.integers(0, len(w0), len(w0))
                i1 = rng.integers(0, len(fut), len(fut))
                bt0, ba0 = stat(w0.attrs["y"][i0], w0.attrs["s"][i0])
                bt1, ba1 = stat(fut.attrs["y"][i1], fut.attrs["s"][i1])
                diffs_t.append(bt1 - bt0)
                diffs_a.append(ba1 - ba0)
        b = np.array(base)
        rows.append({"model": model, "d_tpr1": round(b[:, 0].mean(), 4),
                     "d_tpr1_lo": round(np.percentile(diffs_t, 2.5), 4),
                     "d_tpr1_hi": round(np.percentile(diffs_t, 97.5), 4),
                     "d_auc": round(b[:, 1].mean(), 4),
                     "d_auc_lo": round(np.percentile(diffs_a, 2.5), 4),
                     "d_auc_hi": round(np.percentile(diffs_a, 97.5), 4)})
    return pd.DataFrame(rows)


def strata(scores: dict, is_root: pd.Series):
    """C7: tach root / path. Nguong van chon tren TOAN BO val (giong van hanh that)."""
    rows = []
    for (model, seed), d in scores.items():
        val = d[d["set"] == "val"]
        thr = X.thr_at_fpr(val["label"].to_numpy(), val["score"].to_numpy(), FPR)
        t = d[d["set"] != "val"].copy()
        t["stratum"] = np.where(is_root.loc[t["row_id"]].to_numpy(), "root", "path")
        fut = (t["set"] != "W0") & ~t["set"].isin(C.LOCKED)
        t.loc[fut, "period"] = "future"
        t.loc[t["set"] == "W0", "period"] = "W0"
        for keys, g in list(t.groupby(["set", "stratum"])) + \
                [((p + "_pooled", s), g) for (p, s), g in t.dropna(subset=["period"])
                 .groupby(["period", "stratum"])]:
            y, sc = g["label"].to_numpy(), g["score"].to_numpy()
            both = 0 < y.sum() < len(y)
            rows.append({"model": model, "seed": seed, "set": keys[0], "stratum": keys[1],
                         "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                         "tpr1": (sc[y == 1] > thr).mean() if y.sum() else np.nan,
                         "fpr1_real": (sc[y == 0] > thr).mean() if (1 - y).sum() else np.nan,
                         "auc": roc_auc_score(y, sc) if both else np.nan})
    S = pd.DataFrame(rows).groupby(["model", "set", "stratum"]).mean(numeric_only=True)
    S = S.drop(columns="seed").reset_index().round(4)
    summ = []
    for m, g in S.groupby("model"):
        def get(setn, st, col="tpr1"):
            v = g[(g["set"] == setn) & (g["stratum"] == st)][col]
            return float(v.iloc[0]) if len(v) else np.nan
        n0 = {st: get("W0_pooled", st, "n_pos") for st in ("root", "path")}
        nf = {st: get("future_pooled", st, "n_pos") for st in ("root", "path")}
        w0_root = n0["root"] / (n0["root"] + n0["path"])
        fu_root = nf["root"] / (nf["root"] + nf["path"])
        t0 = {st: get("W0_pooled", st) for st in ("root", "path")}
        tf = {st: get("future_pooled", st) for st in ("root", "path")}
        raw0 = w0_root * t0["root"] + (1 - w0_root) * t0["path"]
        rawf = fu_root * tf["root"] + (1 - fu_root) * tf["path"]
        rew = w0_root * tf["root"] + (1 - w0_root) * tf["path"]
        summ.append({"model": m, "root_share_phish_W0": round(w0_root, 3),
                     "root_share_phish_future": round(fu_root, 3),
                     "tpr1_W0": round(raw0, 4), "tpr1_future": round(rawf, 4),
                     "tpr1_future_W0mix": round(rew, 4),
                     "d_raw": round(rawf - raw0, 4), "d_W0mix": round(rew - raw0, 4),
                     "tpr1_W0_root": t0["root"], "tpr1_future_root": tf["root"],
                     "tpr1_W0_path": t0["path"], "tpr1_future_path": tf["path"]})
    return S, pd.DataFrame(summ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.DATA_FILE))
    ap.add_argument("--out", default=str(C.RESULTS))
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out)
    if not (out / "scores").is_dir():
        sys.exit(f"Chua co {out / 'scores'}: hay chay run_e1_e2.py voi --out {a.out} truoc.")
    df = pd.read_csv(a.data, usecols=["url_norm", "label", "quarter", "etld1", "tld", "path_depth",
                                      "length"], low_memory=False)
    df["label"] = df["label"].astype(int)
    comp = composition(df)
    comp.to_csv(out / "diag_quarters.csv", index=False)

    scores = {}
    for f in sorted((out / "scores").glob("P2_*_s[0-9].csv.gz")):
        _, model, seed = f.name[:-7].split("_")
        scores[(model, int(seed[1:]))] = pd.read_csv(f)
    if not scores:
        sys.exit("khong co file diem P2")
    etld = df["etld1"].astype(str)
    etld.index = np.arange(len(df))           # row_id = chi so dong (giong exp_data.load)
    R = per_model(scores, etld)
    R.to_csv(out / "diag_models.csv", index=False)
    CI = drift_ci(scores, a.boot, np.random.default_rng(0))
    CI.to_csv(out / "diag_drift_ci.csv", index=False)
    is_root = pd.Series(((df["path_depth"] == 0) &
                         ~df["url_norm"].astype(str).str.contains("?", regex=False)).to_numpy())
    ST, SS = strata(scores, is_root)
    ST.to_csv(out / "diag_strata.csv", index=False)
    SS.to_csv(out / "diag_strata_summary.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    print(comp.to_string(index=False))
    print()
    cols = ["model", "set", "tpr1", "fpr1_real", "auc", "auc_dombal", "drift_side"]
    print(R[cols].to_string(index=False))
    print()
    print(CI.to_string(index=False))
    print()
    print(SS.to_string(index=False))
    print(f"\nDa ghi diag_*.csv vao {out}")


if __name__ == "__main__":
    main()
