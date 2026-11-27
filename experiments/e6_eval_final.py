"""E6b - Danh gia mo hinh CUOI cua E3 (khong train lai) tren hai kiem chung bo sung:

  python experiments\\e6_eval_final.py

 (1) STRONG  : tap khoa JPCERT 2026Q2-Q3 voi tan cong manh hon: CUNG seed nhu tap khoa chinh,
               k = 32 ung vien / ke hoach (thay vi 8), surrogate = lexical + CNN-BiLSTM (thay vi chi lexical).
               Sinh 1 lan -> adv_<ten>_locked_strong.csv.gz
 (2) EXTERNAL: phishing OpenPhish 2026Q2-Q3 (domain chua tung thay) vs benign locked_heldout JPCERT,
               kem tap doi khang transfer cua OpenPhish (e6_build_external.py).
 (3) EXT-TIME: mo hinh dong bang (U0) va mo hinh cuoi tren TUNG quy OpenPhish 2024Q4-2026Q3 (AUC, TPR@1%).
 (4) Shortcut : Formal-7 (LR 7 dac trung hinh thuc, train tren JPCERT train) tren OpenPhish vs benign.

Nguong: giu nguong cua buoc cuoi (val 2026Q1), nhu e3_locked_eval. Dau ra: results\\e6\\final_*.csv/.md
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, "reconfigure"):          # console Windows (cp1252) khong in duoc Δ, ±
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3_attacks as A           # noqa: E402
import exp_config as C           # noqa: E402
import exp_data as D             # noqa: E402
import exp_features as F         # noqa: E402
from analyze_e1_e2 import to_md  # noqa: E402
from analyze_e3 import MODEL_LABEL, MODELS, POLICIES, POLICY_LABEL  # noqa: E402
from e3_gen_adv import COLS, EnsembleSurrogate  # noqa: E402
from e3_locked_eval import _Unpickler, metrics  # noqa: E402
from e3_models import TorchCL, XGBCL  # noqa: E402

FEAT = COLS
MAIN_POLICIES = ["U0", "U1", "U3", "U4", "U5", "U8", "RACL", "RACLnB"]


def gen_strong_locked(df, base_adv: Path, path: Path, k, sur_max, rng_seed):
    """Tan cong manh tren CUNG seed cua tap khoa chinh."""
    base = pd.read_csv(base_adv, usecols=["task", "seed_row_id"]).drop_duplicates()
    rng = np.random.default_rng(rng_seed)
    known = df[~df["quarter"].isin(C.LOCKED) & (df["split"] == "train")]
    kws = A.keywords_from(known.loc[known["label"] == 1, "etld1"])
    sur = EnsembleSurrogate(rng_seed).fit(known.sample(min(sur_max, len(known)), random_state=0))
    out = []
    for q in C.LOCKED:
        ids = set(base.loc[base["task"] == q, "seed_row_id"])
        seeds = df[df["row_id"].isin(ids)]
        cand = []
        for rid, url in zip(seeds["row_id"], seeds["url_norm"]):
            for plan, d, chain, rec in A.candidates_for_seed(url, rng, kws, k):
                rec.update(task=q, seed_row_id=rid, family=plan, depth=d, chain=chain, label=1)
                cand.append(rec)
        cd = pd.DataFrame(cand)
        cd["sur_score"] = sur.score(cd)
        cd["order"] = np.arange(len(cd))
        g = cd.groupby(["seed_row_id", "family"], sort=False)
        out += [cd.loc[g["order"].idxmin()].assign(kind="rand"),
                cd.loc[g["sur_score"].idxmin()].assign(kind="transfer")]
        print(f"  {q}: {len(seeds)} seed, {len(cd):,} ung vien, surrogate goc {sur.score(seeds).mean():.3f} "
              f"-> transfer {out[-1]['sur_score'].mean():.3f}", flush=True)
    adv = pd.concat(out, ignore_index=True)
    adv = adv[["task", "seed_row_id", "kind", "family", "depth", "chain", "label", "sur_score"] + COLS]
    adv.to_csv(path, index=False, compression="gzip")
    return adv


def make_pool(clean, adv):
    parts = [clean[FEAT + ["label", "task"]].assign(set="clean", seed=-1, family="")]
    if adv is not None:
        parts.append(adv[FEAT + ["label", "task"]].assign(
            set=np.where(adv["kind"].to_numpy() == "transfer", "adv", "adv_rand"),
            seed=adv["seed_row_id"].to_numpy(), family=adv["family"].to_numpy()))
    return pd.concat(parts, ignore_index=True)


def per_quarter(pool, s, thr1, quarters):
    rows = []
    for q in quarters:
        g = pool[(pool["task"] == q) & (pool["set"] == "clean")]
        y, sc = g["label"].to_numpy(), s[g.index.to_numpy()]
        if 0 < y.sum() < len(y):
            rows.append({"quarter": q, "auc": roc_auc_score(y, sc), "tpr1": (sc[y == 1] > thr1).mean(),
                         "fpr1_real": (sc[y == 0] > thr1).mean()})
    return rows


def table(L, cols, title):
    P = L[L["quarter"] == "pooled"]
    agg = P.groupby(["model", "policy"])[cols].agg(["mean", "std"])
    out = []
    for (model, policy), r in agg.iterrows():
        row = {"model": MODEL_LABEL.get(model, model), "policy": POLICY_LABEL.get(policy, policy),
               "seeds": int(P[(P.model == model) & (P.policy == policy)]["seed"].nunique())}
        for c in cols:
            mu, sd = r[(c, "mean")], r[(c, "std")]
            row[c] = f"{mu:.3f} ± {0 if np.isnan(sd) else sd:.3f}"
        row["_k"] = (MODELS.index(model) if model in MODELS else 9,
                     POLICIES.index(policy) if policy in POLICIES else 99)
        out.append(row)
    T = pd.DataFrame(out).sort_values("_k").drop(columns="_k")
    return title + "\n\n" + to_md(T), T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.DATA_FILE))
    ap.add_argument("--e3", default=str(C.RESULTS.parent / "e3"))
    ap.add_argument("--out", default=str(C.RESULTS.parent / "e6"))
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--surrogate-max", type=int, default=100000)
    ap.add_argument("--policies", nargs="+", default=MAIN_POLICIES)
    ap.add_argument("--bert-name", default=None)
    a = ap.parse_args()
    e3, out, data = Path(a.e3), Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    df = D.load(data)
    stem = data.name.replace(".csv.gz", "")

    # ------------------------------------------------ du lieu
    base_adv = data.parent / f"adv_{stem}_locked.csv.gz"
    if not base_adv.exists():
        sys.exit(f"chua co {base_adv.name}: chay e3_locked_eval.py truoc")
    sp = data.parent / f"adv_{stem}_locked_strong.csv.gz"
    if sp.exists():
        strong = pd.read_csv(sp, low_memory=False)
        print(f"dung tap manh da sinh: {sp.name}")
    else:
        print(f"sinh tap doi khang MANH cho tap khoa (k={a.k}, surrogate lexical + CNN-BiLSTM) ...")
        strong = gen_strong_locked(df, base_adv, sp, a.k, a.surrogate_max, 2029)
    base = pd.read_csv(base_adv, low_memory=False)
    locked_clean = df[df["quarter"].isin(C.LOCKED) & (df["split"] == "locked_heldout")].assign(
        task=lambda d: d["quarter"])
    ext_p, ext_adv_p = data.parent / "ext_openphish.csv.gz", data.parent / "adv_ext_openphish.csv.gz"
    if not ext_p.exists():
        sys.exit("chua co ext_openphish.csv.gz: chay e6_build_external.py truoc")
    ext = pd.read_csv(ext_p, low_memory=False)
    ext_adv = pd.read_csv(ext_adv_p, low_memory=False)
    ext_q = sorted(ext["task"].unique())
    benign_q = df[(df["label"] == 0) & df["split"].isin(["heldout", "locked_heldout"]) & df["quarter"].isin(ext_q)]
    benign_q = benign_q.assign(task=benign_q["quarter"])

    pools = {
        "strong": make_pool(locked_clean, strong),
        "base": make_pool(locked_clean, base),
        "ext": make_pool(pd.concat([benign_q[benign_q["task"].isin(C.LOCKED)], ext[ext["task"].isin(C.LOCKED)]]),
                         ext_adv[ext_adv["task"].isin(C.LOCKED)]),
        "ext_time": make_pool(pd.concat([benign_q, ext]), None),
    }
    for k, p in pools.items():
        print(f"pool {k}: {len(p):,} URL")

    # ------------------------------------------------ (4) shortcut Formal-7 tren nguon ngoai
    tr = df[(df["split"] == "train") & ~df["quarter"].isin(C.LOCKED)]
    f7 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(
        F.formal7(tr).to_numpy(), tr["label"].to_numpy())
    pe = pools["ext_time"]
    s7 = f7.predict_proba(F.formal7(pe).to_numpy())[:, 1]
    rows7 = []
    for q in ext_q + ["pooled"]:
        g = pe if q == "pooled" else pe[pe["task"] == q]
        y = g["label"].to_numpy()
        rows7.append({"quarter": q, "n_phish": int(y.sum()), "n_benign": int((1 - y).sum()),
                      "formal7_auc": roc_auc_score(y, s7[g.index.to_numpy()])})
    S7 = pd.DataFrame(rows7)
    S7.to_csv(out / "final_ext_formal7.csv", index=False)
    print(S7.to_string(index=False))

    # ------------------------------------------------ mo hinh cuoi
    runs = []
    for f in sorted((e3 / "matrix").glob("*_s[0-9].csv")):
        model, policy, seed = f.stem.split("_")[0], f.stem.split("_")[1], int(f.stem.split("_")[2][1:])
        if policy not in a.policies:
            continue
        ck = e3 / "ckpt" / f"{f.stem}_last.pkl"
        m = pd.read_csv(f, usecols=["step", "thr1", "thr01"])
        T = m["step"].max()
        if ck.exists():
            runs.append((model, policy, seed, ck, float(m.loc[m.step == T, "thr1"].iloc[0]),
                         float(m.loc[m.step == T, "thr01"].iloc[0]), T))
    cfgs = {k: dict(v) for k, v in C.MODELS.items()}
    if a.bert_name:
        cfgs["bert"]["name"] = a.bert_name
    res = {k: [] for k in ("strong", "base", "ext")}
    rows_t = []
    enc, xgbX = {}, {}
    for model, policy, seed, ck, thr1, thr01, T in runs:
        t0 = time.time()
        with open(ck, "rb") as fh:
            st = _Unpickler(fh).load()
        if st["step"] != T:
            continue
        if model != "xgb":
            mm = TorchCL(model, cfgs[model], print).load(st["model"], seed)
        scores = {}
        for name, p in pools.items():
            if model == "xgb":
                if name not in xgbX:
                    xgbX[name] = XGBCL.features(p)
                scores[name] = st["model"].predict_proba(xgbX[name])[:, 1]
            else:
                key = (model, name)
                if key not in enc:
                    enc = {k_: v for k_, v in enc.items() if k_[0] == model}
                    enc[key] = mm.encode(p["url_norm"])
                scores[name] = mm.predict_enc(enc[key])
        if model != "xgb":
            del mm
        for name in ("strong", "base", "ext"):
            for r in metrics(pools[name], scores[name], thr1, thr01):
                res[name].append({"model": model, "policy": policy, "seed": seed, **r})
        for r in per_quarter(pools["ext_time"], scores["ext_time"], thr1, ext_q):
            rows_t.append({"model": model, "policy": policy, "seed": seed, **r})
        b = [r for r in res["base"] if r["model"] == model and r["policy"] == policy and r["seed"] == seed
             and r["quarter"] == "pooled"][0]
        s_ = [r for r in res["strong"] if r["model"] == model and r["policy"] == policy and r["seed"] == seed
              and r["quarter"] == "pooled"][0]
        e_ = [r for r in res["ext"] if r["model"] == model and r["policy"] == policy and r["seed"] == seed
              and r["quarter"] == "pooled"][0]
        print(f"  {model} {policy} s{seed}: adv worst AUC base {b['auc_adv_worst']:.3f} -> strong "
              f"{s_['auc_adv_worst']:.3f} | OpenPhish AUC {e_['auc']:.3f}, adv worst {e_['auc_adv_worst']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    cols = ["auc", "auc_adv_worst", "tpr1", "tpr1_adv_worst", "fpr1_real"]
    md = []
    for name, title in (("base", "Tap khoa JPCERT, tan cong chinh (k=8, surrogate lexical)"),
                        ("strong", "Tap khoa JPCERT, tan cong MANH (cung seed, k=32, surrogate lexical + CNN-BiLSTM)"),
                        ("ext", "Nguon ngoai OpenPhish 2026Q2-Q3 (domain chua thay) vs benign khoa JPCERT")):
        L = pd.DataFrame(res[name])
        L.to_csv(out / f"final_{name}_long.csv", index=False)
        txt, _ = table(L, cols, "### " + title)
        md.append(txt)
    Tt = pd.DataFrame(rows_t)
    Tt.to_csv(out / "final_ext_time_long.csv", index=False)
    piv = (Tt[Tt.policy.isin(["U0", "U1", "U3", "U8", "RACL"])]
           .groupby(["model", "policy", "quarter"])[["auc", "tpr1"]].mean().round(3)
           .unstack("quarter"))
    piv.columns = [f"{m}_{q}" for m, q in piv.columns]
    md.append("### OpenPhish theo quy (U0 = mo hinh W0 dong bang; chinh sach khac = mo hinh cuoi)\n\n"
              + to_md(piv.reset_index()))
    md.append("### Shortcut Formal-7 tren OpenPhish vs benign\n\n" + to_md(S7.round(3)))
    (out / "final_eval.md").write_text("\n\n".join(md), encoding="utf-8")
    print(f"\nDa ghi {out / 'final_eval.md'}")


if __name__ == "__main__":
    main()
