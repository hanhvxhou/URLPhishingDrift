"""E8 - hai phan tich bo sung theo phan bien (khong train lai mo hinh chinh).

  python experiments\\e8_oracle_cost.py oracle            # (A) ~ vai phut
  python experiments\\e8_oracle_cost.py cost              # (B) tong hop sau khi chay run_e3 do chi phi

(A) ORACLE: mo hinh CUOI cua E3 tren tap khoa 2026Q2-Q3 (va OpenPhish neu co). So sanh
    - nguong VAL (2026Q1, dung trong bai): TPR, TPR^w, FPR thuc te tren benign khoa;
    - nguong ORACLE: dat lai dung 1% FPR tren chinh benign cua tap khoa (chi de doi chieu - ngoai le).
    Kem do toc do suy luan (ms / 1.000 URL) cho tung mo hinh.
    Dau ra: results\\e8\\oracle_long.csv, oracle_eval.md, inference.md
(B) COST: doc results\\e8_cost\\cost\\*.csv (run_e3 ghi khi cap nhat) -> thoi gian / lan cap nhat,
    so dong huan luyen, GPU dinh, s / 1.000 dong; uoc tinh chi phi U1 o buoc cuoi (du lieu tich luy
    lon nhat) bang toc do do duoc x so dong train tich luy that.
    Dau ra: results\\e8\\cost.md
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_config as C           # noqa: E402
import exp_data as D             # noqa: E402
import exp_metrics as X          # noqa: E402
from analyze_e1_e2 import to_md  # noqa: E402
from analyze_e3 import MODEL_LABEL, MODELS, POLICIES, POLICY_LABEL  # noqa: E402
from e3_locked_eval import _Unpickler, metrics  # noqa: E402
from e3_models import TorchCL, XGBCL  # noqa: E402
from e6_eval_final import make_pool  # noqa: E402

MAIN_POLICIES = ["U0", "U1", "U3", "U4", "U5", "U8", "RACL", "RACLnB"]


def fmt(L, cols, keys=("model", "policy")):
    agg = L.groupby(list(keys))[cols].agg(["mean", "std"])
    out = []
    for (model, policy), r in agg.iterrows():
        row = {"model": MODEL_LABEL.get(model, model), "policy": POLICY_LABEL.get(policy, policy),
               "seeds": int(L[(L.model == model) & (L.policy == policy)]["seed"].nunique())}
        for c in cols:
            mu, sd = r[(c, "mean")], r[(c, "std")]
            row[c] = f"{mu:.3f} ± {0 if np.isnan(sd) else sd:.3f}"
        row["_k"] = (MODELS.index(model) if model in MODELS else 9,
                     POLICIES.index(policy) if policy in POLICIES else 99)
        out.append(row)
    return pd.DataFrame(out).sort_values("_k").drop(columns="_k")


def pooled(rows):
    return [r for r in rows if r["quarter"] == "pooled"][0]


def oracle(a):
    e3, out, data = Path(a.e3), Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    df = D.load(data)
    stem = data.name.replace(".csv.gz", "")
    base_p = data.parent / f"adv_{stem}_locked.csv.gz"
    if not base_p.exists():
        sys.exit(f"chua co {base_p.name}: chay e3_locked_eval.py truoc")
    base = pd.read_csv(base_p, low_memory=False)
    locked_clean = df[df["quarter"].isin(C.LOCKED) & (df["split"] == "locked_heldout")].assign(
        task=lambda d: d["quarter"])
    pools = {"jpcert": make_pool(locked_clean, base)}
    ext_p, ext_adv_p = data.parent / "ext_openphish.csv.gz", data.parent / "adv_ext_openphish.csv.gz"
    if ext_p.exists() and ext_adv_p.exists():
        ext = pd.read_csv(ext_p, low_memory=False)
        ext_adv = pd.read_csv(ext_adv_p, low_memory=False)
        bq = locked_clean[locked_clean["label"] == 0]
        pools["openphish"] = make_pool(pd.concat([bq, ext[ext["task"].isin(C.LOCKED)]], ignore_index=True),
                                       ext_adv[ext_adv["task"].isin(C.LOCKED)])
    for k, p in pools.items():
        print(f"pool {k}: {len(p):,} URL ({int((p['set'] == 'clean').sum()):,} sach)")

    runs = []
    for f in sorted((e3 / "matrix").glob("*_s[0-9].csv")):
        model, policy, sd = f.stem.split("_")[0], f.stem.split("_")[1], int(f.stem.split("_")[2][1:])
        if policy not in a.policies or model not in a.models:
            continue
        ck = e3 / "ckpt" / f"{f.stem}_last.pkl"
        m = pd.read_csv(f, usecols=["step", "thr1", "thr01"])
        T = m["step"].max()
        if ck.exists():
            runs.append((model, policy, sd, ck, float(m.loc[m.step == T, "thr1"].iloc[0]),
                         float(m.loc[m.step == T, "thr01"].iloc[0]), T))
    if not runs:
        sys.exit("khong tim thay checkpoint *_last.pkl trong " + str(e3 / "ckpt"))
    cfgs = {k: dict(v) for k, v in C.MODELS.items()}
    if a.bert_name:
        cfgs["bert"]["name"] = a.bert_name

    rows, speed, enc, xgbX = [], [], {}, {}
    timed = set()
    for model, policy, sd, ck, thr1, thr01, T in runs:
        with open(ck, "rb") as fh:
            st = _Unpickler(fh).load()
        if st["step"] != T:
            continue
        mm = None if model == "xgb" else TorchCL(model, cfgs[model], print).load(st["model"], sd)
        for name, p in pools.items():
            if model == "xgb":
                if name not in xgbX:
                    xgbX[name] = XGBCL.features(p)
                s = st["model"].predict_proba(xgbX[name])[:, 1]
            else:
                key = (model, name)
                if key not in enc:
                    enc = {k_: v for k_, v in enc.items() if k_[0] == model}
                    enc[key] = mm.encode(p["url_norm"])
                s = mm.predict_enc(enc[key])
            cl = (p["set"] == "clean").to_numpy()
            y = p.loc[cl, "label"].to_numpy()
            thr_or = X.thr_at_fpr(y, s[cl], 0.01)            # dung 1% FPR tren benign cua tap danh gia
            rv, ro = pooled(metrics(p, s, thr1, thr01)), pooled(metrics(p, s, thr_or, thr01))
            rows.append({"model": model, "policy": policy, "seed": sd, "pool": name,
                         "fpr_val_thr": rv["fpr1_real"], "tpr_val_thr": rv["tpr1"],
                         "tpr_w_val_thr": rv["tpr1_adv_worst"], "fpr_oracle": ro["fpr1_real"],
                         "tpr_oracle": ro["tpr1"], "tpr_w_oracle": ro["tpr1_adv_worst"],
                         "auc": rv["auc"], "auc_w": rv["auc_adv_worst"]})
        # toc do suy luan: do 1 lan / mo hinh (kien truc nhu nhau giua cac chinh sach)
        if model not in timed:
            urls = locked_clean["url_norm"].sample(min(a.n_speed, len(locked_clean)), random_state=0)
            sub = locked_clean.loc[urls.index]
            reps = []
            for _ in range(3):
                t0 = time.perf_counter()
                if model == "xgb":
                    st["model"].predict_proba(XGBCL.features(sub))
                else:
                    mm.predict_enc(mm.encode(sub["url_norm"]))
                reps.append(time.perf_counter() - t0)
            speed.append({"model": MODEL_LABEL.get(model, model), "n_urls": len(sub),
                          "ms_per_1k_urls": round(1000 * np.median(reps) / len(sub) * 1000, 1),
                          "note": "trich dac trung + suy luan, median 3 lan"})
            timed.add(model)
        print(f"  {model} {policy} s{sd}: " + " | ".join(
            f"{r['pool']}: FPR {r['fpr_val_thr']:.3f} TPR {r['tpr_val_thr']:.3f} -> oracle {r['tpr_oracle']:.3f}"
            for r in rows if r['model'] == model and r['policy'] == policy and r['seed'] == sd), flush=True)
        mm = None

    L = pd.DataFrame(rows)
    L.to_csv(out / "oracle_long.csv", index=False)
    cols = ["fpr_val_thr", "tpr_val_thr", "tpr_w_val_thr", "fpr_oracle", "tpr_oracle", "tpr_w_oracle"]
    md = ["### E8a - nguong val (2026Q1, dung trong bai) vs nguong oracle (dung 1% FPR tren benign tap khoa)\n",
          "Oracle chi de doi chieu: dung nhan cua tap danh gia, khong thay the ket qua chinh.\n"]
    for name in pools:
        md.append(f"\n#### {name}\n\n" + to_md(fmt(L[L["pool"] == name], cols)))
    (out / "oracle_eval.md").write_text("\n".join(md), encoding="utf-8")
    (out / "inference.md").write_text("### Toc do suy luan\n\n" + to_md(pd.DataFrame(speed)), encoding="utf-8")
    print(f"\nDa ghi {out / 'oracle_eval.md'} va {out / 'inference.md'}")


def cost(a):
    out, data = Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.cost_dir).glob("*.csv"))
    if not files:
        sys.exit(f"khong co file chi phi trong {a.cost_dir}: chay run_e3 do chi phi truoc (xem run_e8.ps1)")
    L = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    L = L.drop_duplicates(["model", "policy", "step"], keep="last")
    L["sec_per_1k_rows"] = L["update_sec"] / L["n_fit"] * 1000
    # U1 o buoc cuoi: so dong train tich luy that cua moi quy phat trien
    df = D.load(data)
    tr = df[(df["split"] == "train") & ~df["quarter"].isin(C.LOCKED)]
    n_cum_final = len(tr)
    n_quarter_mean = tr.groupby("quarter").size().mean()
    rows = []
    for (model, policy), g in L.groupby(["model", "policy"]):
        r = {"model": MODEL_LABEL.get(model, model), "policy": POLICY_LABEL.get(policy, policy),
             "steps_measured": f"{g.step.min()}-{g.step.max()}",
             "rows_per_update": f"{g.n_fit.mean():,.0f}",
             "sec_per_update": f"{g.update_sec.mean():.1f}",
             "sec_per_1k_rows": f"{g.sec_per_1k_rows.mean():.2f}",
             "gpu_peak_mb": "-" if g.gpu_peak_mb.isna().all() else f"{g.gpu_peak_mb.max():,.0f}",
             "buffer_urls": int(g.replay_buffer.max() + g.adv_buffer.max())}
        if policy == "U1":   # chi phi tang theo du lieu tich luy -> uoc tinh o buoc cuoi
            r["est_sec_final_step"] = f"{g.sec_per_1k_rows.mean() * n_cum_final / 1000:.0f}"
            r["rows_final_step"] = f"{n_cum_final:,}"
        else:
            r["est_sec_final_step"] = f"{g.sec_per_1k_rows.mean() * g.n_fit.mean() / 1000:.0f}"
            r["rows_final_step"] = f"~{g.n_fit.mean():,.0f}"
        r["_k"] = (MODELS.index(model) if model in MODELS else 9,
                   POLICIES.index(policy) if policy in POLICIES else 99)
        rows.append(r)
    T = pd.DataFrame(rows).sort_values("_k").drop(columns="_k")
    head = ("### E8b - chi phi cap nhat (seed 0; thoi gian gom sinh bien the/distill, khong gom danh gia)\n\n"
            f"Train tich luy o buoc cuoi: {n_cum_final:,} dong; trung binh moi quy: {n_quarter_mean:,.0f} dong.\n"
            "est_sec_final_step: U1 = toc do do duoc x du lieu tich luy cuoi; chinh sach khac ~ khong doi theo t.\n\n")
    (out / "cost.md").write_text(head + to_md(T), encoding="utf-8")
    L.to_csv(out / "cost_long.csv", index=False)
    print(head + to_md(T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["oracle", "cost"])
    ap.add_argument("--data", default=str(C.DATA_FILE))
    ap.add_argument("--e3", default=str(C.RESULTS.parent / "e3"))
    ap.add_argument("--out", default=str(C.RESULTS.parent / "e8"))
    ap.add_argument("--cost-dir", default=str(C.RESULTS.parent / "e8_cost" / "cost"))
    ap.add_argument("--models", nargs="+", default=["xgb", "cnn", "bert"])
    ap.add_argument("--policies", nargs="+", default=MAIN_POLICIES)
    ap.add_argument("--n-speed", type=int, default=10000)
    ap.add_argument("--bert-name", default=None)
    a = ap.parse_args()
    oracle(a) if a.part == "oracle" else cost(a)


if __name__ == "__main__":
    main()
