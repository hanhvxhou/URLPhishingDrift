"""Chay E1/E2: huan luyen mo hinh KHONG cap nhat tren P0/P1/P2, luu diem cho val va moi tap test.

Vi du (PowerShell, tai thu muc goc du an):
  python experiments\\run_e1_e2.py --models formal7 xgb            # nhanh, CPU
  python experiments\\run_e1_e2.py --models cnn bert --seeds 0      # GPU
  python experiments\\run_e1_e2.py                                  # tat ca, 3 seed
Chay lai se BO QUA cac to hop da co file diem (resume). Dung --force de chay lai.
Tap khoa 2026Q2-Q3 chi duoc them khi co --include-locked (chi dung 1 lan o cuoi).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_config as C          # noqa: E402
import exp_data as D            # noqa: E402
import exp_features as F        # noqa: E402
import exp_models as M          # noqa: E402


def feature_cache(df, out_dir: Path, log):
    """Tinh dac trung 1 lan cho toan bo du lieu, luu .parquet/.pkl de cac lan sau dung lai."""
    cache = {}
    for name, fn in (("formal7", F.formal7), ("lexical", F.lexical)):
        p = out_dir / f"feat_{name}.pkl"
        if p.exists():
            X = pd.read_pickle(p)
            if len(X) == len(df):
                cache[name] = X
                continue
        t0 = time.time()
        X = fn(df)
        X.index = df["row_id"].to_numpy()
        X.to_pickle(p)
        log(f"tinh dac trung {name}: {X.shape} ({time.time() - t0:.0f}s)")
        cache[name] = X
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.DATA_FILE))
    ap.add_argument("--out", default=str(C.RESULTS))
    ap.add_argument("--models", nargs="+", default=list(C.MODELS))
    ap.add_argument("--protocols", nargs="+", default=["P2", "P1", "P0"])
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--include-locked", action="store_true",
                    help="THEM tap khoa 2026Q2-Q3 vao P2 (chi chay 1 lan cuoi cung)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fast", action="store_true", help="giam epoch/so cay de chay thu")
    ap.add_argument("--bert-name", default=None, help="vd __tiny__ de test offline")
    ap.add_argument("--w0", nargs="+", default=C.W0,
                    help="cac quy train cua P2, vd --w0 2020Q1 2020Q2 2020Q3 2020Q4 (nho doi --out)")
    ap.add_argument("--max-train", type=int, default=0, help="gioi han so dong train (0 = khong)")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    logf = open(out / "run_log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    cfgs = {k: dict(v) for k, v in C.MODELS.items()}
    if a.fast:
        cfgs["xgb"].update(n_estimators=100)
        cfgs["cnn"].update(epochs=1)
        cfgs["bert"].update(epochs=1)
    if a.bert_name:
        cfgs["bert"]["name"] = a.bert_name
    json.dump({"cfgs": cfgs, "args": vars(a), "W0": a.w0, "locked": C.LOCKED},
              open(out / "config_used.json", "w"), indent=2, default=str)

    df = D.load(a.data)
    log(f"nap {len(df):,} dong tu {a.data}")
    cache = feature_cache(df, out, log)
    suffix = "_locked" if a.include_locked else ""

    for seed in a.seeds:
        P = D.protocols(df, seed, include_locked=a.include_locked, w0=a.w0)
        for pname in a.protocols:
            train, val, tests = P[pname]
            if a.max_train and len(train) > a.max_train:
                train = train.sample(a.max_train, random_state=seed)
            for mname in a.models:
                f = out / "scores" / f"{pname}_{mname}_s{seed}{suffix}.csv.gz"
                if f.exists() and not a.force:
                    log(f"bo qua {f.name} (da co)")
                    continue
                log(f"== {pname} | {mname} | seed {seed} | train {len(train):,} "
                    f"(phish {int(train.label.sum()):,}) val {len(val):,}")
                t0 = time.time()
                model = M.REGISTRY[mname](cache=cache, **cfgs[mname]).fit(train, val, seed, log=log)
                parts = [("val", "val", val)] + [(k, k, v) for k, v in tests.items() if len(v)]
                frames = []
                for set_name, _, d in parts:
                    s = model.predict(d)
                    frames.append(pd.DataFrame({
                        "row_id": d["row_id"].to_numpy(), "set": set_name,
                        "quarter": d["quarter"].to_numpy(), "label": d["label"].to_numpy(),
                        "near_dup_train": d["near_dup_train"].to_numpy(),
                        "skel_in_train": D.skeleton_seen(train, d), "score": s}))
                pd.concat(frames).to_csv(f, index=False, compression="gzip")
                log(f"   xong {f.name} ({time.time() - t0:.0f}s)")
                del model
                try:
                    import torch
                    torch.cuda.empty_cache()
                except ImportError:
                    pass
    log("HOAN TAT")


if __name__ == "__main__":
    main()
