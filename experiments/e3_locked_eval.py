"""Danh gia MOT LAN tren tap khoa 2026Q2-Q3 cho cac mo hinh cuoi cua E3/E4 (giao thuc: chi mo o cuoi).

  python experiments\\e3_locked_eval.py
Khong train lai: nap mo hinh sau buoc cuoi (2026Q1) tu results\\e3\\ckpt\\<model>_<policy>_s<seed>_last.pkl,
giu nguong da chon o buoc cuoi (val 2026Q1), cham tren:
  * sach   : URL split locked_heldout cua 2026Q2, 2026Q3 (domain chua tung xuat hien)
  * doi khang: tap transfer sinh rieng cho 2 quy khoa (seed = phishing locked_heldout; surrogate va tu khoa
               chi dung du lieu train <= 2026Q1). Sinh 1 lan, luu adv_<ten>_locked.csv.gz.
Day la danh gia tuong lai that su (2 quy sau buoc cap nhat cuoi), dung lam bang chung khong tinh chinh theo test.
Dau ra (results\\e3\\): locked_eval_long.csv, locked_eval.csv/.md
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

if hasattr(sys.stdout, "reconfigure"):          # console Windows (cp1252) khong in duoc Δ, ±
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3_attacks as A           # noqa: E402
import exp_config as C           # noqa: E402
import exp_data as D             # noqa: E402
from analyze_e1_e2 import to_md  # noqa: E402
from analyze_e3 import MODEL_LABEL, MODELS, POLICIES, POLICY_LABEL  # noqa: E402
from e3_gen_adv import COLS, Surrogate  # noqa: E402
from e3_models import TorchCL, XGBCL  # noqa: E402


class _Unpickler(pickle.Unpickler):
    """Checkpoint do run_e3.py (chay nhu script) luu lop Reservoir duoi ten __main__ -> tro ve run_e3."""
    def find_class(self, module, name):
        if module == "__main__":
            import run_e3  # noqa: F401
            module = "run_e3"
        return super().find_class(module, name)


def gen_locked_adv(df, path, n_seeds, k, sur_max, rng_seed):
    rng = np.random.default_rng(rng_seed)
    known = df[~df["quarter"].isin(C.LOCKED) & (df["split"] == "train")]
    kws = A.keywords_from(known.loc[known["label"] == 1, "etld1"])
    sur = Surrogate(rng_seed).fit(known.sample(min(sur_max, len(known)), random_state=0))
    out = []
    for q in C.LOCKED:
        seeds = df[(df["quarter"] == q) & (df["split"] == "locked_heldout") & (df["label"] == 1)]
        if len(seeds) > n_seeds:
            seeds = seeds.sample(n_seeds, random_state=int(rng.integers(1 << 31)))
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
        print(f"  {q}: {len(seeds)} seed, {len(cd):,} ung vien", flush=True)
    adv = pd.concat(out, ignore_index=True)
    adv = adv[["task", "seed_row_id", "kind", "family", "depth", "chain", "label", "sur_score"] + COLS]
    adv.to_csv(path, index=False, compression="gzip")
    return adv


def metrics(pool, s, thr1, thr01):
    rows = []
    for q in list(C.LOCKED) + ["pooled"]:
        g = pool if q == "pooled" else pool[pool["task"] == q]
        cl = g[g["set"] == "clean"]
        y, sc = cl["label"].to_numpy(), s[cl.index.to_numpy()]
        bn = sc[y == 0]
        r = {"quarter": q, "n_clean": len(cl),
             "auc": roc_auc_score(y, sc) if 0 < y.sum() < len(y) else np.nan,
             "tpr1": (sc[y == 1] > thr1).mean(), "tpr01": (sc[y == 1] > thr01).mean(),
             "fpr1_real": (bn > thr1).mean()}
        for st in ("adv", "adv_rand"):
            a = g[g["set"] == st]
            if a.empty:
                continue
            sa = s[a.index.to_numpy()]
            worst = pd.Series(sa, index=a["seed"].to_numpy()).groupby(level=0).min().to_numpy()
            tag = "" if st == "adv" else "_rand"
            r[f"auc_adv_worst{tag}"] = roc_auc_score(np.r_[np.ones(len(worst)), np.zeros(len(bn))],
                                                     np.r_[worst, bn])
            r[f"tpr1_adv_worst{tag}"] = (worst > thr1).mean()
            r[f"auc_adv_all{tag}"] = roc_auc_score(np.r_[np.ones(len(sa)), np.zeros(len(bn))], np.r_[sa, bn])
            if st == "adv":
                for fam, ff in a.groupby("family"):
                    sf = s[ff.index.to_numpy()]
                    r[f"auc_{fam}"] = roc_auc_score(np.r_[np.ones(len(sf)), np.zeros(len(bn))], np.r_[sf, bn])
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.DATA_FILE))
    ap.add_argument("--out", default=str(C.RESULTS.parent / "e3"))
    ap.add_argument("--seeds-per-quarter", type=int, default=500)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--surrogate-max", type=int, default=100000)
    ap.add_argument("--bert-name", default=None)
    a = ap.parse_args()
    out, data = Path(a.out), Path(a.data)
    df = D.load(data)
    advp = data.parent / f"adv_{data.name.replace('.csv.gz', '')}_locked.csv.gz"
    if advp.exists():
        adv = pd.read_csv(advp, low_memory=False)
        print(f"dung tap doi khang khoa da sinh: {advp.name}")
    else:
        print("sinh tap doi khang cho 2 quy khoa ...")
        adv = gen_locked_adv(df, advp, a.seeds_per_quarter, a.k, a.surrogate_max, 2027)
    feat = ["url_norm", "host_ascii", "etld1", "tld", "is_ip", "is_idn", "has_userinfo", "length", "path_depth"]
    clean = df[df["quarter"].isin(C.LOCKED) & (df["split"] == "locked_heldout")]
    pool = pd.concat([clean[feat + ["label"]].assign(task=clean["quarter"].to_numpy(), set="clean", seed=-1,
                                                     family=""),
                      adv[feat + ["label", "task"]].assign(
                          set=np.where(adv["kind"].to_numpy() == "transfer", "adv", "adv_rand"),
                          seed=adv["seed_row_id"].to_numpy(), family=adv["family"].to_numpy())],
                     ignore_index=True)
    print(f"pool tap khoa: sach {len(clean):,} (phishing {int(clean.label.sum()):,}), "
          f"doi khang {len(adv):,}")
    cfgs = {k: dict(v) for k, v in C.MODELS.items()}
    if a.bert_name:
        cfgs["bert"]["name"] = a.bert_name

    runs = []
    for f in sorted((out / "matrix").glob("*_s[0-9].csv")):
        model, policy, seed = f.stem.split("_")[0], f.stem.split("_")[1], int(f.stem.split("_")[2][1:])
        ck = out / "ckpt" / f"{f.stem}_last.pkl"
        m = pd.read_csv(f, usecols=["step", "thr1", "thr01"])
        T = m["step"].max()
        if not ck.exists():
            continue
        runs.append((model, policy, seed, ck, float(m.loc[m.step == T, "thr1"].iloc[0]),
                     float(m.loc[m.step == T, "thr01"].iloc[0]), T))
    if not runs:
        sys.exit("khong thay checkpoint cuoi trong results\\e3\\ckpt")
    rows, enc_cache = [], {}
    xgb_X = None
    for model, policy, seed, ck, thr1, thr01, T in runs:
        t0 = time.time()
        with open(ck, "rb") as fh:
            st = _Unpickler(fh).load()
        if st["step"] != T:
            print(f"bo qua {ck.name}: checkpoint o buoc {st['step']}, chua xong ({T})")
            continue
        if model == "xgb":
            if xgb_X is None:
                xgb_X = XGBCL.features(pool)
            s = st["model"].predict_proba(xgb_X)[:, 1]
        else:
            mm = TorchCL(model, cfgs[model], print).load(st["model"], seed)
            if model not in enc_cache:
                enc_cache = {model: mm.encode(pool["url_norm"])}
            s = mm.predict_enc(enc_cache[model])
            del mm
        for r in metrics(pool, s, thr1, thr01):
            rows.append({"model": model, "policy": policy, "seed": seed, **r})
        print(f"  {model} {policy} s{seed}: AUC {rows[-1]['auc']:.3f} | AUC adv worst "
              f"{rows[-1].get('auc_adv_worst', np.nan):.3f} | TPR@1% {rows[-1]['tpr1']:.3f} "
              f"(FPR thuc {rows[-1]['fpr1_real']:.3f}) ({time.time() - t0:.0f}s)", flush=True)
    L = pd.DataFrame(rows)
    L.to_csv(out / "locked_eval_long.csv", index=False)
    P = L[L["quarter"] == "pooled"]
    cols = ["auc", "auc_adv_worst", "tpr1", "tpr1_adv_worst", "fpr1_real", "auc_adv_all"]
    agg = P.groupby(["model", "policy"])[cols].agg(["mean", "std"])
    tab = []
    for (model, policy), r in agg.iterrows():
        row = {"model": MODEL_LABEL.get(model, model), "policy": POLICY_LABEL.get(policy, policy),
               "seeds": int(P[(P.model == model) & (P.policy == policy)]["seed"].nunique())}
        for c in cols:
            mu, sd = r[(c, "mean")], r[(c, "std")]
            row[c] = f"{mu:.3f} ± {0 if np.isnan(sd) else sd:.3f}"
        row["_k"] = (MODELS.index(model) if model in MODELS else 9,
                     POLICIES.index(policy) if policy in POLICIES else 99)
        tab.append(row)
    T_ = pd.DataFrame(tab).sort_values("_k").drop(columns="_k")
    T_ = T_.rename(columns={"auc": "AUC sạch", "auc_adv_worst": "AUC adv worst", "tpr1": "TPR@1%",
                            "tpr1_adv_worst": "TPR@1% adv worst", "fpr1_real": "FPR thực @1%",
                            "auc_adv_all": "AUC adv (mọi biến thể)"})
    T_.to_csv(out / "locked_eval.csv", index=False)
    (out / "locked_eval.md").write_text(
        f"Tap khoa {', '.join(C.LOCKED)} (gop), mo hinh sau buoc cuoi, nguong tu val 2026Q1.\n\n" + to_md(T_),
        encoding="utf-8")
    pd.set_option("display.width", 250)
    print(T_.to_string(index=False))
    print(f"\nDa ghi locked_eval.md vao {out}")


if __name__ == "__main__":
    main()
