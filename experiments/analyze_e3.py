"""Phan tich E3: BWT, Robust-BWT, Robust forgetting, Delta-BWT (co CI), FWT, AUT, NFR.

  python experiments\\analyze_e3.py
  python experiments\\analyze_e3.py                    (chi so chinh: AUC worst-case tren tap transfer)
  python experiments\\analyze_e3.py --metric tpr1      (bao cao kem: TPR@FPR 1%)

Ky hieu (Giao thuc, muc 'Chi so va cong thuc'):
  R_{t,i}    TPR@FPR 1% cua mo hinh sau buoc t tren H_i (sach)
  Ra_{t,i}   cung chi so tren tap doi khang co dinh D_adv_i
             --adv-set adv (transfer, mac dinh) | adv_rand ;  --adv-group worst (mac dinh) | all
             'worst' = ti le seed ma MOI bien the deu bi phat hien (robust TPR chat nhat)
             'all'   = ti le bien the bi phat hien (dinh nghia goc trong giao thuc)
  BWT   = 1/(T) * sum_{i<T} (R_{T,i} - R_{i,i})            (GEM; T = buoc cuoi, i = 0..T-1)
  RBWT  = nhu BWT tren Ra
  RF    = 1/T * sum_{i<T} (max_{i<=l<T} Ra_{l,i} - Ra_{T,i})   (Chaudhry et al.)
  F     = nhu RF tren R sach;  dF = RF - F  (robustness bi quen nhieu hon hieu nang sach?)
  Vol   = trung binh theo ky i cua do lech chuan R_{l,i} qua cac buoc l >= i; RVol tren Ra; dVol = RVol - Vol
  dBWT  = RBWT - BWT  (gia thuyet trung tam RQ2: dBWT < 0)
  rBWT, rRBWT, d_rBWT: ban tuong doi = sum_i(R_{T,i}-R_{i,i}) / sum_i R_{i,i} (ti so cua trung binh),
                       loai anh huong cua viec Ra thap hon R
  FWT   = 1/T * sum_{i>=1} (R_{i-1,i} - R^{U0}_{0,i})       (loi so voi khong cap nhat)
  AUT   = AUT(P), P(k) = R_{k-1,k}; AUT_adv tuong tu tren Ra
CI 95%: bootstrap 2000 lan, lay lai ca seed lan ky i.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):          # console Windows (cp1252) khong in duoc Δ, ±
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_config as C          # noqa: E402
import exp_metrics as X         # noqa: E402
from analyze_e1_e2 import to_md  # noqa: E402

MODEL_LABEL = {"xgb": "XGBoost", "cnn": "CNN-BiLSTM", "bert": "DistilBERT"}
POLICY_LABEL = {"U0": "U0 frozen", "U1": "U1 cumulative", "U3": "U3 fine-tune", "U4": "U4 replay",
                "U5": "U5 EWC", "U8": "U8 adv. FT"}
MODELS = ["xgb", "cnn", "bert"]
POLICIES = ["U0", "U1", "U3", "U4", "U5", "U8"] + [f"U8-F{k}" for k in range(1, 7)]
POLICY_LABEL.update({f"U8-F{k}": f"U8 bo F{k}" for k in range(1, 7)})
POLICIES += ["RACL", "RACLnA", "RACLnB", "RACLnC"] + [f"RACL-F{k}" for k in range(1, 7)]
POLICY_LABEL.update({"RACL": "RACL-URL", "RACLnA": "RACL không replay (A)",
                     "RACLnB": "RACL không distill (B)", "RACLnC": "RACL không nhiễu (C)"})
POLICY_LABEL.update({f"RACL-F{k}": f"RACL bo F{k}" for k in range(1, 7)})


def matrices(L, metric, adv_set, adv_group, clean_set="clean"):
    """{(model, policy, seed): (tasks, R, Ra)} voi R, Ra kich thuoc (T+1) x N."""
    out = {}
    for key, g in L.groupby(["model", "policy", "seed"]):
        tasks = list(dict.fromkeys(g.sort_values("step")["train_task"]))
        T = g["step"].max()
        if T + 1 < len(tasks) or g["step"].nunique() != T + 1:
            continue
        ti = {t: i for i, t in enumerate(tasks)}

        def mat(sub):
            M = np.full((T + 1, len(tasks)), np.nan)
            for s, task, v in zip(sub["step"], sub["task"], sub[metric]):
                if task in ti:
                    M[s, ti[task]] = v
            return M
        R = mat(g[(g["set"] == clean_set) & (g["group"] == "all")])
        Ra = mat(g[(g["set"] == adv_set) & (g["group"] == adv_group)])
        out[key] = (tasks, R, Ra)
    return out


def per_task_terms(R, Ra):
    """Cac thanh phan theo ky i (i = 0..T-1) de tinh trung binh va bootstrap."""
    T = R.shape[0] - 1
    i = np.arange(T)
    bwt = R[T, i] - R[i, i]
    rbwt = Ra[T, i] - Ra[i, i]
    rf = np.array([np.nanmax(Ra[k:T, k]) - Ra[T, k] for k in i])
    cf = np.array([np.nanmax(R[k:T, k]) - R[T, k] for k in i])
    # ban tuong doi = ti so cua trung binh (on dinh khi Ra_{i,i} nho): sum(R_T,i - R_i,i) / sum(R_i,i)
    # do bien dong: do lech chuan cua R_{l,i} qua cac buoc l >= i (ky i da duoc hoc)
    vol = np.array([np.nanstd(R[k:, k]) for k in i])
    rvol = np.array([np.nanstd(Ra[k:, k]) for k in i])
    return dict(BWT=bwt, RBWT=rbwt, RF=rf, F=cf, dBWT=rbwt - bwt, dF=rf - cf, Vol=vol, RVol=rvol,
                dVol=rvol - vol,
                _num_c=bwt, _den_c=R[i, i], _num_a=rbwt, _den_a=Ra[i, i])


def rel(tt, idx=None):
    sl = slice(None) if idx is None else idx
    rb = np.nansum(tt["_num_c"][sl]) / max(np.nansum(tt["_den_c"][sl]), 1e-9)
    ra = np.nansum(tt["_num_a"][sl]) / max(np.nansum(tt["_den_a"][sl]), 1e-9)
    return rb, ra, ra - rb


def summarize(M, nfr, boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    rows, ci_rows = [], []
    u0 = {(m, s): v for (m, p, s), v in M.items() if p == "U0"}
    for (model, policy) in sorted({(m, p) for m, p, _ in M}, key=lambda k: (MODELS.index(k[0]),
                                                                            POLICIES.index(k[1]))):
        keys = [k for k in M if k[0] == model and k[1] == policy]
        terms, scal = [], []
        for k in keys:
            tasks, R, Ra = M[k]
            T = R.shape[0] - 1
            tt = per_task_terms(R, Ra)
            terms.append(tt)
            P = [R[k_ - 1, k_] for k_ in range(1, T + 1)]
            Pa = [Ra[k_ - 1, k_] for k_ in range(1, T + 1)]
            fwt = np.nan
            if (model, k[2]) in u0:
                R0 = u0[(model, k[2])][1]
                fwt = float(np.nanmean([R[k_ - 1, k_] - R0[0, k_] for k_ in range(1, T + 1)]))
            nf = nfr[(nfr.model == model) & (nfr.policy == policy) & (nfr.seed == k[2])]
            scal.append(dict(ACC=np.nanmean(R[T]), ACC_adv=np.nanmean(Ra[T]), AUT=X.aut(P),
                             AUT_adv=X.aut(Pa), FWT=fwt,
                             NFR=nf["nfr_clean"].mean() if "nfr_clean" in nf else np.nan,
                             AdvNFR=nf["nfr_adv"].mean() if "nfr_adv" in nf else np.nan,
                             **{n: float(np.nanmean(v)) for n, v in tt.items() if not n.startswith("_")},
                             **dict(zip(("rBWT", "rRBWT", "d_rBWT"), rel(tt)))))
        S = pd.DataFrame(scal)
        r = {"model": MODEL_LABEL[model], "policy": POLICY_LABEL[policy], "seeds": len(keys)}
        for c in S.columns:
            r[c] = S[c].mean()
            r[c + "_sd"] = S[c].std(ddof=0)
        # bootstrap theo (seed, ky)
        for name in ("BWT", "RBWT", "dBWT", "F", "RF", "dF", "Vol", "RVol", "dVol", "d_rBWT"):
            nT = len(terms[0]["BWT"])
            stats = []
            for _ in range(boot):
                si = rng.integers(0, len(terms), len(terms))
                ii = rng.integers(0, nT, nT)
                if name == "d_rBWT":
                    stats.append(np.mean([rel(terms[k], ii)[2] for k in si]))
                else:
                    stats.append(np.nanmean(np.vstack([terms[k][name][ii] for k in si])))
            lo, hi = np.nanpercentile(stats, [2.5, 97.5])
            mean = (np.mean([rel(t)[2] for t in terms]) if name == "d_rBWT"
                    else np.nanmean(np.vstack([t[name] for t in terms])))
            ci_rows.append({"model": MODEL_LABEL[model], "policy": POLICY_LABEL[policy], "metric": name,
                            "mean": mean, "lo": lo, "hi": hi,
                            "verdict": "<0" if hi < 0 else (">0" if lo > 0 else "~0")})
        rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(ci_rows)


def fmt_table(S):
    cols = [("ACC", "ACC"), ("AUT", "AUT"), ("AUT_adv", "AUT adv"), ("FWT", "FWT"), ("BWT", "BWT"),
            ("RBWT", "Robust-BWT"), ("dBWT", "ΔBWT"), ("d_rBWT", "ΔBWT tương đối"), ("F", "F"), ("RF", "RF"),
            ("dF", "RF − F"), ("Vol", "Vol"), ("RVol", "Vol adv"), ("NFR", "NFR"), ("AdvNFR", "Adv-NFR")]
    out = S[["model", "policy", "seeds"]].copy()
    for c, name in cols:
        out[name] = [("-" if np.isnan(m) else f"{m:+.3f} ± {s:.3f}" if c in ("FWT", "BWT", "RBWT", "dBWT", "d_rBWT", "dF")
                      else f"{m:.3f} ± {s:.3f}") for m, s in zip(S[c], S[c + "_sd"])]
    return out


def heatmaps(M, models, policy, path, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [m for m in models if any(k[0] == m and k[1] == policy for k in M)]
    if not keys:
        return
    fig, axes = plt.subplots(len(keys), 2, figsize=(10, 4.2 * len(keys)), dpi=130, squeeze=False)
    for r, model in enumerate(keys):
        mats = [M[k] for k in M if k[0] == model and k[1] == policy]
        tasks = mats[0][0]
        for c, (idx, title) in enumerate(((1, "R (sạch)"), (2, f"R^adv ({label})"))):
            A = np.nanmean(np.stack([m[idx] for m in mats]), 0)
            ax = axes[r, c]
            im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            ax.set_title(f"{MODEL_LABEL[model]} · {POLICY_LABEL[policy]} · {title}", fontsize=9, loc="left")
            ax.set_xlabel("Kỳ test i", fontsize=8)
            ax.set_ylabel("Sau bước cập nhật t", fontsize=8)
            step = max(1, len(tasks) // 8)
            ax.set_xticks(range(0, len(tasks), step))
            ax.set_xticklabels(tasks[::step], rotation=60, fontsize=7)
            ax.set_yticks(range(0, len(tasks), step))
            ax.set_yticklabels(tasks[::step], fontsize=7)
            ax.plot([-0.5, len(tasks) - 0.5], [-0.5, len(tasks) - 0.5], color="#999999", lw=0.8, ls=":")
            fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def bwt_plot(CI, path, label):
    """Diem BWT va Robust-BWT (CI 95%) cho moi (mo hinh, chinh sach)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = CI[CI.metric.isin(["BWT", "RBWT"])].copy()
    d["key"] = d["model"] + " · " + d["policy"]
    keys = list(dict.fromkeys(d["key"]))
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(keys) + 1.4), dpi=150)
    col = {"BWT": "#2a78d6", "RBWT": "#eb6834"}
    lab = {"BWT": "BWT (sạch)", "RBWT": f"Robust-BWT ({label})"}
    for j, met in enumerate(["BWT", "RBWT"]):
        g = d[d.metric == met].set_index("key").reindex(keys)
        y = np.arange(len(keys)) + (j - 0.5) * 0.28
        ax.errorbar(g["mean"], y, xerr=[g["mean"] - g["lo"], g["hi"] - g["mean"]], fmt="o", ms=6,
                    color=col[met], ecolor=col[met], elinewidth=2, capsize=0, label=lab[met],
                    markeredgecolor="white")
    ax.axvline(0, color="#999999", lw=1)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels(keys, fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("Thay đổi TPR@1% trên các kỳ cũ sau bước cuối (âm = quên)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.RESULTS.parent / "e3"))
    ap.add_argument("--metric", default="auc", choices=["auc", "tpr1", "tpr01"],
                    help="mac dinh auc (chi so chinh RQ2, chot 12/11/2026); tpr1 = diem van hanh")
    ap.add_argument("--adv-set", default="adv", help="adv | adv_rand | adv_strong | ext_adv (E6)")
    ap.add_argument("--clean-set", default="clean", help="clean | ext (E6: phishing OpenPhish vs benign sach)")
    ap.add_argument("--adv-group", default="worst", help="worst | all | F1..F6 | MIX2 | MIX3")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    files = sorted((out / "matrix").glob("*_s[0-9].csv"))
    if not files:
        sys.exit(f"khong co ket qua trong {out / 'matrix'}")
    L = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    nf = [f.with_name(f.stem + "_nfr.csv") for f in files]
    parts = []
    for f in nf:
        if f.exists():
            mo, po, se = f.stem.split("_")[:3]
            parts.append(pd.read_csv(f).assign(model=mo, policy=po, seed=int(se[1:])))
    nfr = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["model", "policy", "seed", "nfr_clean", "nfr_adv"])
    M = matrices(L, a.metric, a.adv_set, a.adv_group, a.clean_set)
    if not M:
        sys.exit("chua co lan chay nao xong du cac buoc")
    tag = f"{a.metric}_{a.adv_set}_{a.adv_group}" + ("" if a.clean_set == "clean" else f"_{a.clean_set}")
    S, CI = summarize(M, nfr, a.boot)
    S.to_csv(out / f"e3_summary_{tag}.csv", index=False)
    CI.to_csv(out / f"e3_ci_{tag}.csv", index=False)
    T1 = fmt_table(S)
    (out / f"e3_table_{tag}.md").write_text(to_md(T1), encoding="utf-8")
    ci_show = CI.copy()
    for c in ("mean", "lo", "hi"):
        ci_show[c] = ci_show[c].round(4)
    (out / f"e3_ci_{tag}.md").write_text(to_md(ci_show), encoding="utf-8")
    label = f"{'transfer' if a.adv_set == 'adv' else 'rand'}, {a.adv_group}"
    bwt_plot(CI, out / f"fig_e3_bwt_{tag}.png", label)
    for pol in ("U3", "U4", "U1", "U8"):
        heatmaps(M, MODELS, pol, out / f"fig_e3_heat_{pol}_{tag}.png", label)
    # E2 bo sung: robust TPR cua mo hinh dong bang (U0, buoc 0) theo ky
    e2 = L[(L.policy == "U0") & (L.step == 0) & (L.group.isin(["all", "worst"]))]
    e2 = e2.groupby(["model", "task", "set", "group"])[a.metric].mean().unstack(["set", "group"])
    e2.to_csv(out / f"e2_adv_frozen_{a.metric}.csv")
    pd.set_option("display.width", 250)
    print(T1.to_string(index=False))
    print()
    print(ci_show[ci_show.metric.isin(["dBWT", "d_rBWT", "dF", "dVol"])].to_string(index=False))
    print(f"\nDa ghi ket qua E3 ({tag}) vao {out}")


if __name__ == "__main__":
    main()
