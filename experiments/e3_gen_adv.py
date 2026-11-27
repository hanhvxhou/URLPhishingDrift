"""Sinh tap doi khang CO DINH D_adv_i cho moi ky test i (W0, 2020Q3, ..., 2026Q1).

  python experiments\\e3_gen_adv.py                  (mac dinh 500 seed / ky, k = 8 ung vien)

Seed = URL phishing trong heldout H_i (khong bao gio dung de train).
Moi seed, moi ke hoach (F1..F6 do sau 1; MIX2, MIX3 = chuoi ngau nhien do sau 2, 3):
  * sinh toi da k ung vien hop le khac nhau;
  * 'rand'     : ung vien dau tien  -> do robustness voi bien doi tu nhien;
  * 'transfer' : ung vien co diem THAP NHAT tren mo hinh thay the (surrogate) -> tap doi khang chinh.
Surrogate cua ky i = trung binh XGBoost lexical + Logistic Regression tren n-gram ky tu, train tren
du lieu TRAIN cac ky <= i (ke tan cong chi biet qua khu). Surrogate khac mo hinh dich (tan cong
chuyen giao A2), nen tap khong phu thuoc mo hinh duoc danh gia va co dinh qua moi buoc cap nhat.
Tu khoa combosquat cua ky i lay tu phishing TRAIN cac quy TRUOC i.

Dau ra: data/processed/adv_<ten du lieu>.csv.gz va adv_<ten>_stats.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):          # console Windows (cp1252) khong in duoc Δ, ±
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3_attacks as A          # noqa: E402
import exp_config as C          # noqa: E402
import exp_features as F        # noqa: E402

COLS = ["url_norm", "host_ascii", "etld1", "tld", "is_ip", "is_idn", "has_userinfo", "length",
        "path_depth"]


def adv_path(data: Path, tag: str = "") -> Path:
    stem = data.name.replace(".csv.gz", "")
    return data.parent / (f"adv_{stem}_{tag}.csv.gz" if tag else f"adv_{stem}.csv.gz")


class NeuralSurrogate:
    """E6 - surrogate manh hon: CNN-BiLSTM ky tu (khac ho mo hinh voi surrogate lexical), train lai
    tich luy tren du lieu train cac ky <= i, seed rieng (777) khac moi seed cua mo hinh dich."""
    def __init__(self, seed, epochs=2):
        self.seed, self.epochs = seed, epochs

    def fit(self, d: pd.DataFrame):
        from e3_models import TorchCL
        cfg = dict(C.MODELS["cnn"])
        self.m = TorchCL("cnn", cfg, lambda *_: None)
        va = d.sample(min(5000, len(d) // 10), random_state=self.seed)
        tr = d.drop(va.index)
        self.m.new_model(self.seed).train(tr["url_norm"], tr["label"], va["url_norm"], va["label"],
                                          self.epochs, cfg["lr"], self.seed)
        return self

    def score(self, d: pd.DataFrame) -> np.ndarray:
        return self.m.predict_enc(self.m.encode(d["url_norm"].astype(str).tolist()))


class EnsembleSurrogate:
    """Trung binh surrogate lexical (XGB + n-gram) va surrogate neural (CNN-BiLSTM)."""
    def __init__(self, seed):
        self.parts = [Surrogate(seed), NeuralSurrogate(777 + seed % 7)]

    def fit(self, d):
        for p in self.parts:
            p.fit(d)
        return self

    def score(self, d):
        return np.mean([p.score(d) for p in self.parts], axis=0)


def make_surrogate(kind: str, seed: int):
    return {"lex": Surrogate, "cnn": NeuralSurrogate, "ens": EnsembleSurrogate}[kind](seed)


class Surrogate:
    """Trung binh 2 mo hinh nhanh tren CPU: XGBoost lexical + LR tren n-gram ky tu (2-5)."""
    def __init__(self, seed):
        self.seed = seed

    def fit(self, d: pd.DataFrame):
        import xgboost as xgb
        from sklearn.feature_extraction.text import HashingVectorizer
        from sklearn.linear_model import SGDClassifier
        y = d["label"].to_numpy()
        self.xgb = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                     tree_method="hist", n_jobs=-1, random_state=self.seed)
        self.xgb.fit(F.lexical(d).to_numpy(dtype=np.float32), y)
        self.hv = HashingVectorizer(analyzer="char", ngram_range=(2, 5), n_features=2 ** 20,
                                    alternate_sign=False, norm="l2")
        self.lr = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=20, tol=None,
                                random_state=self.seed)
        self.lr.fit(self.hv.transform(d["url_norm"].astype(str)), y)
        return self

    def score(self, d: pd.DataFrame) -> np.ndarray:
        a = self.xgb.predict_proba(F.lexical(d).to_numpy(dtype=np.float32))[:, 1]
        b = self.lr.predict_proba(self.hv.transform(d["url_norm"].astype(str)))[:, 1]
        return (a + b) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.DATA_FILE))
    ap.add_argument("--seeds-per-task", type=int, default=500)
    ap.add_argument("--k", type=int, default=8, help="so ung vien moi ke hoach")
    ap.add_argument("--surrogate-max", type=int, default=100000, help="so dong train toi da cua surrogate")
    ap.add_argument("--rng", type=int, default=2026)
    ap.add_argument("--w0", nargs="+", default=C.W0)
    ap.add_argument("--surrogate", default="lex", choices=["lex", "cnn", "ens"],
                    help="E6: lex (mac dinh, tap chinh) | cnn | ens = lex + CNN-BiLSTM")
    ap.add_argument("--tag", default="", help="E6: hau to ten file, vd 'strong' -> adv_<ten>_strong.csv.gz")
    ap.add_argument("--seeds-from", default=None,
                    help="E6: dung lai dung cac seed cua mot tap doi khang da sinh (mac dinh: tap chinh khi co --tag)")
    a = ap.parse_args()
    data = Path(a.data)
    df = pd.read_csv(data, usecols=["label", "quarter", "split"] + COLS, low_memory=False)
    df["label"] = df["label"].astype(int)
    df = df.reset_index(drop=True)
    df["row_id"] = np.arange(len(df))
    df = df[~df["quarter"].isin(C.LOCKED)]
    df["task"] = np.where(df["quarter"].isin(a.w0), "W0", df["quarter"])
    tasks = ["W0"] + sorted(t for t in df["task"].unique() if t != "W0")
    rng = np.random.default_rng(a.rng)
    seeds_from = a.seeds_from or (str(adv_path(data)) if a.tag else None)
    fixed = None
    if seeds_from:
        sf = pd.read_csv(seeds_from, usecols=["task", "seed_row_id"]).drop_duplicates()
        fixed = sf.groupby("task")["seed_row_id"].apply(list).to_dict()
        print(f"dung lai seed cua {Path(seeds_from).name}: {len(sf):,} seed")
    out_rows, stats = [], []
    t_start = time.time()
    for ti, task in enumerate(tasks):
        g = df[df["task"] == task]
        seeds = g[(g["split"] == "heldout") & (g["label"] == 1)]
        if fixed is not None:
            seeds = seeds[seeds["row_id"].isin(fixed.get(task, []))]
        elif len(seeds) > a.seeds_per_task:
            seeds = seeds.sample(a.seeds_per_task, random_state=int(rng.integers(1 << 31)))
        first_q = min(g["quarter"])
        hist = df[(df["quarter"] < first_q) & (df["split"] == "train") & (df["label"] == 1)]
        if hist.empty:
            hist = g[(g["split"] == "train") & (g["label"] == 1)]
        kws = A.keywords_from(hist["etld1"])
        # surrogate: train cac ky <= i
        known = df[df["task"].isin(tasks[:ti + 1]) & (df["split"] == "train")]
        if len(known) > a.surrogate_max:
            known = known.sample(a.surrogate_max, random_state=ti)
        sur = make_surrogate(a.surrogate, a.rng + ti).fit(known)
        # ung vien
        cand = []
        for rid, url in zip(seeds["row_id"], seeds["url_norm"]):
            for plan, d, chain, rec in A.candidates_for_seed(url, rng, kws, a.k):
                rec.update(task=task, seed_row_id=rid, family=plan, depth=d, chain=chain, label=1)
                cand.append(rec)
        cd = pd.DataFrame(cand)
        cd["sur_score"] = sur.score(cd)
        cd["order"] = np.arange(len(cd))
        grp = cd.groupby(["seed_row_id", "family"], sort=False)
        rand = cd.loc[grp["order"].idxmin()].assign(kind="rand")
        trans = cd.loc[grp["sur_score"].idxmin()].assign(kind="transfer")
        seed_sc = sur.score(seeds)
        out_rows += [rand, trans]
        st = {"task": task, "seeds": len(seeds), "candidates": len(cd),
              "sur_seed_mean": round(float(seed_sc.mean()), 3),
              "sur_rand_mean": round(float(rand["sur_score"].mean()), 3),
              "sur_transfer_mean": round(float(trans["sur_score"].mean()), 3),
              "keywords": " ".join(kws[:6])}
        stats.append(st)
        print(f"{task}: {len(seeds)} seed, {len(cd):,} ung vien | diem surrogate: goc "
              f"{st['sur_seed_mean']} / rand {st['sur_rand_mean']} / transfer {st['sur_transfer_mean']} "
              f"({time.time() - t_start:.0f}s)", flush=True)
    out = pd.concat(out_rows, ignore_index=True)
    out = out[["task", "seed_row_id", "kind", "family", "depth", "chain", "label", "sur_score"] + COLS]
    p = adv_path(data, a.tag)
    out.to_csv(p, index=False, compression="gzip")
    st = pd.DataFrame(stats)
    fam = out.groupby(["kind", "family"])["sur_score"].mean().unstack(0).round(3)
    st.to_csv(p.with_name(p.name.replace(".csv.gz", "_stats.csv")), index=False)
    print(st.drop(columns="keywords").to_string(index=False))
    print("\nDiem surrogate trung binh theo ho:\n" + fam.to_string())
    print(f"\nDa ghi {len(out):,} URL doi khang -> {p}")


if __name__ == "__main__":
    main()
