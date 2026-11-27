"""E7 - Tan cong THICH NGHI (adaptive, target-aware) tren tap khoa 2026Q2-Q3.

  python experiments\\e7_adaptive.py                       # mac dinh: moi chinh sach chinh, moi seed
  python experiments\\e7_adaptive.py --seeds 0 1 2         # nhanh hon

Muc dich: tra loi phan bien "chi co tan cong transfer". Ke tan cong co quyen TRUY VAN diem cua chinh
detector dang trien khai (black-box, score-based) - manh hon moi tan cong transfer vi khong can surrogate.

  Vong 1: voi moi seed phishing cua tap khoa chinh (CUNG seed voi tap transfer), sinh toi da k ung vien
          / ke hoach (F1..F6, MIX2, MIX3). Tap ung vien sinh MOT lan, dung chung cho moi mo hinh, va
          moi mo hinh tu chon ung vien co diem THAP NHAT theo diem cua CHINH NO.
  Vong 2: tu ung vien tot nhat cua vong 1 (rieng cho tung mo hinh), sinh them k2 ung vien / ke hoach
          va lai chon diem thap nhat (tim kiem tham lam 2 buoc). Moi bien the van qua normalize_url,
          hop le va dang ky duoc nhu tap chinh.
  So truy van toi da / seed = 8*k (+ 8*k2 neu --rounds 2).

Danh gia mo hinh CUOI cua E3 (khong train lai), nguong = nguong buoc cuoi (val 2026Q1), nhu e3_locked_eval.
Chi so: AUC^w va TPR^w@1% (worst-case moi seed) cho transfer / adaptive-1 / adaptive-2, va ASR =
ti le seed bi phat hien o dang sach nhung lot luoi sau tan cong.
Dau ra: results\\e7\\adaptive_long.csv, adaptive_eval.md
"""
from __future__ import annotations

import argparse
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

if hasattr(sys.stdout, "reconfigure"):          # console Windows (cp1252)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3_attacks as A           # noqa: E402
import exp_config as C           # noqa: E402
import exp_data as D             # noqa: E402
from analyze_e1_e2 import to_md  # noqa: E402
from analyze_e3 import MODEL_LABEL, MODELS, POLICIES, POLICY_LABEL  # noqa: E402
from e3_gen_adv import COLS      # noqa: E402
from e3_locked_eval import _Unpickler  # noqa: E402
from e3_models import TorchCL, XGBCL  # noqa: E402

MAIN_POLICIES = ["U0", "U1", "U3", "U4", "U5", "U8", "RACL"]


def gen_round1(df, seeds, kws, k, rng_seed, path):
    """Tap ung vien vong 1, dung chung cho moi mo hinh."""
    rng = np.random.default_rng(rng_seed)
    rows = []
    for q, rid, url in zip(seeds["task"], seeds["row_id"], seeds["url_norm"]):
        for plan, d, chain, rec in A.candidates_for_seed(url, rng, kws, k):
            rec.update(task=q, seed_row_id=rid, family=plan, depth=d, chain=chain, label=1)
            rows.append(rec)
    cand = pd.DataFrame(rows)[["task", "seed_row_id", "family", "depth", "chain", "label"] + COLS]
    cand.to_csv(path, index=False, compression="gzip")
    return cand


def round2(best_urls, seed_ids, kws, k2, salt):
    """Vong 2: ung vien moi tu bien the tot nhat cua tung seed (rieng cho tung mo hinh)."""
    rows = []
    for rid, url in zip(seed_ids, best_urls):
        rng = np.random.default_rng([int(rid) % (2 ** 31), salt])
        for plan, d, chain, rec in A.candidates_for_seed(url, rng, kws, k2):
            rec.update(seed_row_id=rid, family="R2:" + plan, label=1)
            rows.append(rec)
    if not rows:
        return pd.DataFrame(columns=["seed_row_id", "family", "label"] + COLS)
    return pd.DataFrame(rows)[["seed_row_id", "family", "label"] + COLS]


class Scorer:
    """Cham diem mot checkpoint; cache ma hoa theo (model, ten tap)."""

    def __init__(self, cfgs):
        self.cfgs, self.enc, self.feat = cfgs, {}, {}

    def open(self, model, st, seed):
        self.model, self.st = model, st
        self.mm = None if model == "xgb" else TorchCL(model, self.cfgs[model], print).load(st["model"], seed)

    def score(self, frame, name=None):
        if len(frame) == 0:
            return np.zeros(0)
        if self.model == "xgb":
            key = name and ("xgb", name)
            X = self.feat.get(key) if key else None
            if X is None:
                X = XGBCL.features(frame)
                if key:
                    self.feat[key] = X
            return self.st["model"].predict_proba(X)[:, 1]
        key = name and (self.model, name)
        E = self.enc.get(key) if key else None
        if E is None:
            if key:                          # giu cache cua model hien tai thoi (tiet kiem RAM)
                self.enc = {k_: v for k_, v in self.enc.items() if k_[0] == self.model}
            E = self.mm.encode(frame["url_norm"])
            if key:
                self.enc[key] = E
        return self.mm.predict_enc(E)

    def close(self):
        self.mm = None


def worst_per_seed(seed_ids, scores):
    s = pd.Series(scores, index=np.asarray(seed_ids)).groupby(level=0).min()
    return s


def summarize(y_benign, seed_clean, worst, thr1, tag):
    """AUC^w, TPR^w, ASR cho mot loai tan cong. seed_clean: diem seed sach (index = seed_row_id)."""
    w = worst.reindex(seed_clean.index)
    w = w.fillna(seed_clean)                 # seed khong sinh duoc bien the -> giu URL goc
    w = np.minimum(w.to_numpy(), seed_clean.to_numpy())   # ke tan cong co the giu URL goc
    det = seed_clean.to_numpy() > thr1
    return {f"auc_w_{tag}": roc_auc_score(np.r_[np.ones(len(w)), np.zeros(len(y_benign))], np.r_[w, y_benign]),
            f"tpr1_w_{tag}": float((w > thr1).mean()),
            f"asr_{tag}": float((w[det] <= thr1).mean()) if det.any() else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.DATA_FILE))
    ap.add_argument("--e3", default=str(C.RESULTS.parent / "e3"))
    ap.add_argument("--out", default=str(C.RESULTS.parent / "e7"))
    ap.add_argument("--k", type=int, default=32, help="ung vien / ke hoach, vong 1")
    ap.add_argument("--k2", type=int, default=8, help="ung vien / ke hoach, vong 2")
    ap.add_argument("--rounds", type=int, default=2, choices=[1, 2])
    ap.add_argument("--models", nargs="+", default=["xgb", "cnn", "bert"])
    ap.add_argument("--policies", nargs="+", default=MAIN_POLICIES)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--bert-name", default=None)
    a = ap.parse_args()
    e3, out, data = Path(a.e3), Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    df = D.load(data)
    stem = data.name.replace(".csv.gz", "")

    base_p = data.parent / f"adv_{stem}_locked.csv.gz"
    if not base_p.exists():
        sys.exit(f"chua co {base_p.name}: chay e3_locked_eval.py truoc")
    base = pd.read_csv(base_p, low_memory=False)
    base_tr = base[base["kind"] == "transfer"].reset_index(drop=True)
    seed_ids = base_tr["seed_row_id"].unique()
    seeds = df[df["row_id"].isin(seed_ids)].copy()
    seeds["task"] = seeds["quarter"]
    clean = df[df["quarter"].isin(C.LOCKED) & (df["split"] == "locked_heldout")].reset_index(drop=True)
    benign = clean[clean["label"] == 0].reset_index(drop=True)
    phish = clean[clean["label"] == 1].reset_index(drop=True)
    known = df[~df["quarter"].isin(C.LOCKED) & (df["split"] == "train")]
    kws = A.keywords_from(known.loc[known["label"] == 1, "etld1"])   # chi du lieu truoc tap khoa

    cp = data.parent / f"adv_{stem}_locked_adaptive_k{a.k}.csv.gz"
    if cp.exists():
        cand = pd.read_csv(cp, low_memory=False)
        print(f"dung tap ung vien vong 1 da sinh: {cp.name} ({len(cand):,})")
    else:
        t0 = time.time()
        cand = gen_round1(df, seeds, kws, a.k, 3031, cp)
        print(f"sinh {len(cand):,} ung vien vong 1 cho {len(seeds):,} seed ({time.time() - t0:.0f}s)")
    print(f"seed: {len(seeds):,} | benign khoa: {len(benign):,} | phishing khoa: {len(phish):,}")

    runs = []
    for f in sorted((e3 / "matrix").glob("*_s[0-9].csv")):
        model, policy, sd = f.stem.split("_")[0], f.stem.split("_")[1], int(f.stem.split("_")[2][1:])
        if model not in a.models or policy not in a.policies or (a.seeds is not None and sd not in a.seeds):
            continue
        ck = e3 / "ckpt" / f"{f.stem}_last.pkl"
        m = pd.read_csv(f, usecols=["step", "thr1"])
        T = m["step"].max()
        if ck.exists():
            runs.append((model, policy, sd, ck, float(m.loc[m.step == T, "thr1"].iloc[0]), T))
    if not runs:
        sys.exit("khong tim thay checkpoint *_last.pkl phu hop trong " + str(e3 / "ckpt"))
    runs.sort(key=lambda r: (MODELS.index(r[0]) if r[0] in MODELS else 9, r[2]))
    print(f"{len(runs)} checkpoint se duoc danh gia")

    cfgs = {k: dict(v) for k, v in C.MODELS.items()}
    if a.bert_name:
        cfgs["bert"]["name"] = a.bert_name
    sc = Scorer(cfgs)
    rows = []
    for model, policy, sd, ck, thr1, T in runs:
        t0 = time.time()
        with open(ck, "rb") as fh:
            st = _Unpickler(fh).load()
        if st["step"] != T:
            continue
        sc.open(model, st, sd)
        s_cl = sc.score(clean, "clean")
        s_b = s_cl[(clean["label"] == 0).to_numpy()]
        seed_clean = pd.Series(s_cl, index=clean["row_id"].to_numpy()).reindex(seed_ids)
        if seed_clean.isna().any():
            sys.exit("seed cua tap khoa khong nam trong locked_heldout - kiem tra du lieu")
        y = clean["label"].to_numpy()
        r = {"model": model, "policy": policy, "seed": sd, "auc": roc_auc_score(y, s_cl),
             "tpr1": float((s_cl[y == 1] > thr1).mean()), "fpr1_real": float((s_b > thr1).mean())}
        # transfer (tap khoa chinh, k=8, surrogate lexical)
        s_tr = sc.score(base_tr, "transfer")
        r.update(summarize(s_b, seed_clean, worst_per_seed(base_tr["seed_row_id"], s_tr), thr1, "transfer"))
        # adaptive vong 1
        s_c = sc.score(cand, "cand")
        w1 = worst_per_seed(cand["seed_row_id"], s_c)
        r.update(summarize(s_b, seed_clean, w1, thr1, "adapt1"))
        nq = cand.groupby("seed_row_id").size().reindex(seed_ids).fillna(0).to_numpy()
        if a.rounds == 2:
            arg = pd.DataFrame({"sid": cand["seed_row_id"].to_numpy(), "s": s_c,
                                "u": cand["url_norm"].to_numpy()})
            best = arg.loc[arg.groupby("sid")["s"].idxmin()]
            salt = zlib.crc32(f"{model}|{policy}|{sd}".encode())
            c2 = round2(best["u"].to_numpy(), best["sid"].to_numpy(), kws, a.k2, salt)
            s2 = sc.score(c2)
            w2 = pd.concat([w1, worst_per_seed(c2["seed_row_id"], s2)]).groupby(level=0).min()
            r.update(summarize(s_b, seed_clean, w2, thr1, "adapt2"))
            nq = nq + c2.groupby("seed_row_id").size().reindex(seed_ids).fillna(0).to_numpy()
        r["queries_per_seed"] = float(np.mean(nq))
        sc.close()
        rows.append(r)
        last = "adapt2" if a.rounds == 2 else "adapt1"
        print(f"  {model} {policy} s{sd}: AUC^w transfer {r['auc_w_transfer']:.3f} -> adaptive "
              f"{r['auc_w_' + last]:.3f} | TPR^w {r['tpr1_w_transfer']:.3f} -> {r['tpr1_w_' + last]:.3f} "
              f"| ASR {r['asr_' + last]:.3f} ({time.time() - t0:.0f}s)", flush=True)

    L = pd.DataFrame(rows)
    L.to_csv(out / "adaptive_long.csv", index=False)
    last = "adapt2" if a.rounds == 2 else "adapt1"
    cols = ["auc", "auc_w_transfer", "auc_w_adapt1"] + (["auc_w_adapt2"] if a.rounds == 2 else []) + \
           ["tpr1", "tpr1_w_transfer", f"tpr1_w_{last}", "asr_transfer", f"asr_{last}", "fpr1_real",
            "queries_per_seed"]
    agg = L.groupby(["model", "policy"])[cols].agg(["mean", "std"])
    out_rows = []
    for (model, policy), g in agg.iterrows():
        row = {"model": MODEL_LABEL.get(model, model), "policy": POLICY_LABEL.get(policy, policy),
               "seeds": int(L[(L.model == model) & (L.policy == policy)]["seed"].nunique())}
        for c in cols:
            mu, sdv = g[(c, "mean")], g[(c, "std")]
            row[c] = f"{mu:.0f}" if c == "queries_per_seed" else f"{mu:.3f} ± {0 if np.isnan(sdv) else sdv:.3f}"
        row["_k"] = (MODELS.index(model) if model in MODELS else 9,
                     POLICIES.index(policy) if policy in POLICIES else 99)
        out_rows.append(row)
    Tb = pd.DataFrame(out_rows).sort_values("_k").drop(columns="_k")
    head = (f"### E7 - tan cong thich nghi tren tap khoa 2026Q2-Q3 (k={a.k}" +
            (f", vong 2 k2={a.k2}" if a.rounds == 2 else "") + ", nguong val 2026Q1)\n\n"
            "auc_w_*: AUC worst-case moi seed; tpr1_w_*: TPR worst-case @ nguong 1% FPR; "
            "asr_*: ti le seed bi phat hien o dang sach nhung lot luoi sau tan cong.\n\n")
    (out / "adaptive_eval.md").write_text(head + to_md(Tb), encoding="utf-8")
    print(f"\nDa ghi {out / 'adaptive_eval.md'}")


if __name__ == "__main__":
    main()
