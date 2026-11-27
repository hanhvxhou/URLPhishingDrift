"""Tong hop E1/E2 tu cac file diem: bang chi so, AUT, hinh suy giam theo quy.

  python experiments\\analyze_e1_e2.py
Dau ra (results/e1_e2/):
  metrics_long.csv     moi (protocol, model, seed, set, subset) mot dong
  table_e1.csv/.md     E1: so sanh P0/P1/P2 (mean +- std qua seed)
  table_e2_aut.csv/.md E2: AUT cua F1, TPR@1%, AUC tren P2
  e2_per_quarter.csv   E2: chi so theo tung quy (mean qua seed) - dung lam "table view" cho hinh
  fig_e2_*.png         hinh suy giam theo quy (all va strict)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_config as C          # noqa: E402
import exp_metrics as X         # noqa: E402

MODEL_ORDER = ["formal7", "xgb", "cnn", "bert"]
MODEL_LABEL = {"formal7": "Formal-7 LR", "xgb": "XGBoost (lexical)", "cnn": "CNN-BiLSTM",
               "bert": "DistilBERT"}
# Bang mau phan loai da kiem dinh (thu tu co dinh, khong xoay vong)
COLORS = {"formal7": "#2a78d6", "xgb": "#eb6834", "cnn": "#1baf7a", "bert": "#eda100"}
QPAT = re.compile(r"^\d{4}Q[1-4]$")
MIN_POS = 50                     # quy co it hon so mau phishing nay bi danh dau 'it du lieu'


def score_metrics(f: Path):
    m = re.match(r"(P\d)_(\w+?)_s(\d+)(_locked)?\.csv\.gz$", f.name)
    proto, model, seed, locked = m.group(1), m.group(2), int(m.group(3)), bool(m.group(4))
    d = pd.read_csv(f)
    val = d[d["set"] == "val"]
    vy, vs = val["label"].to_numpy(), val["score"].to_numpy()
    thr = {f"fpr{p}": X.thr_at_fpr(vy, vs, p) for p in C.FPRS}
    thr["f1"] = X.thr_best_f1(vy, vs)
    test = d[d["set"] != "val"].copy()
    groups = {s: g for s, g in test.groupby("set")}
    if proto == "P2":       # gop moi quy tuong lai (khong gom W0) -> so sanh voi P0/P1 o E1
        fut = test[test["set"].map(lambda s: bool(QPAT.match(s)) and
                                   (locked or s not in C.LOCKED))]
        groups["future"] = fut
    rows = []
    for s, g in groups.items():
        for subset, gg in (("all", g), ("strict", g[~g["skel_in_train"].astype(bool)])):
            if len(gg) == 0:
                continue
            r = X.evaluate(gg["label"].to_numpy(), gg["score"].to_numpy(), thr)
            r.update(protocol=proto, model=model, seed=seed, locked=locked, set=s, subset=subset)
            rows.append(r)
    return rows


def fmt(mean, std, pct=True):
    if np.isnan(mean):
        return "-"
    k = 100 if pct else 1
    return f"{mean * k:.1f} ± {std * k:.1f}" if pct else f"{mean:.3f} ± {std:.3f}"


def to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def table_e1(L: pd.DataFrame) -> pd.DataFrame:
    sets = [("P0", "all", "P0 random"), ("P1", "all", "P1 domain-disjoint"),
            ("P2", "W0", "P2 in-time (W0)"), ("P2", "future", "P2 future (pooled)")]
    metrics = [("auc", "AUC", False), ("tpr@0.001", "TPR@0.1%", True), ("tpr@0.01", "TPR@1%", True),
               ("f1", "F1", True)]
    rows = []
    for subset in ("all", "strict"):
        for m in MODEL_ORDER:
            for proto, s, label in sets:
                g = L[(L.model == m) & (L.protocol == proto) & (L.set == s) & (L.subset == subset)]
                if g.empty:
                    continue
                r = {"subset": subset, "model": MODEL_LABEL[m], "protocol": label,
                     "n_test": int(g["n"].iloc[0]), "seeds": len(g)}
                for k, name, pct in metrics:
                    r[name] = fmt(g[k].mean(), g[k].std(ddof=0), pct)
                rows.append(r)
    return pd.DataFrame(rows)


def per_quarter(L: pd.DataFrame) -> pd.DataFrame:
    q = L[(L.protocol == "P2") & L.set.map(lambda s: bool(QPAT.match(s)) or s == "W0")]
    agg = q.groupby(["subset", "model", "set"]).agg(
        n=("n", "first"), n_pos=("n_pos", "first"), auc=("auc", "mean"), auc_sd=("auc", "std"),
        tpr1=("tpr@0.01", "mean"), tpr1_sd=("tpr@0.01", "std"), tpr01=("tpr@0.001", "mean"),
        f1=("f1", "mean"), f1_sd=("f1", "std"), fpr1_real=("fpr_real@0.01", "mean")).reset_index()
    agg["order"] = agg["set"].map(lambda s: "0000" if s == "W0" else s)
    return agg.sort_values(["subset", "model", "order"]).drop(columns="order")


def table_aut(PQ: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset in ("all", "strict"):
        for m in MODEL_ORDER:
            g = PQ[(PQ.subset == subset) & (PQ.model == m) & (PQ.set != "W0")]
            if g.empty:
                continue
            w0 = PQ[(PQ.subset == subset) & (PQ.model == m) & (PQ.set == "W0")]
            rows.append({"subset": subset, "model": MODEL_LABEL[m], "quarters": len(g),
                         "F1 in-time": round(w0["f1"].iloc[0], 3) if len(w0) else np.nan,
                         "AUT(F1)": round(X.aut(g["f1"].to_numpy()), 3),
                         "AUT(TPR@1%)": round(X.aut(g["tpr1"].to_numpy()), 3),
                         "AUT(AUC)": round(X.aut(g["auc"].to_numpy()), 3)})
    return pd.DataFrame(rows)


def plot_curves(PQ: pd.DataFrame, metric: str, ylabel: str, subset: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = PQ[PQ.subset == subset]
    sets = [s for s in g.sort_values("set")["set"].unique() if s != "W0"]
    xs = ["W0"] + sets
    xi = {s: i for i, s in enumerate(xs)}
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150)
    ends = []
    for m in MODEL_ORDER:
        d = g[g.model == m].set_index("set").reindex(xs)
        if d[metric].isna().all():
            continue
        x, y = np.arange(len(xs)), d[metric].to_numpy()
        ax.plot(x, y, color=COLORS[m], lw=2, marker="o", ms=4.5, label=MODEL_LABEL[m],
                markeredgecolor="white", markeredgewidth=1, zorder=3)
        sd = d.get(metric + "_sd")
        if sd is not None and not sd.isna().all():
            ax.fill_between(x, y - sd.fillna(0), y + sd.fillna(0), color=COLORS[m], alpha=0.12, lw=0)
        last = np.flatnonzero(~np.isnan(y))[-1]
        ends.append([y[last], m, last])
    # nhan truc tiep o cuoi duong, tach de khong chong nhau
    ends.sort()
    gap = 0.045 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for yv, m, last in ends:
        ax.annotate(MODEL_LABEL[m], (len(xs) - 1, yv), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color="#333333")
    low = g[(g.model == g.model.iloc[0]) & (g.n_pos < MIN_POS)]["set"]
    for s in low:
        if s in xi:
            ax.axvspan(xi[s] - 0.4, xi[s] + 0.4, color="#999999", alpha=0.10, lw=0)
    ax.axvline(0.5, color="#999999", lw=1, ls=":")
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.5, len(xs) - 0.5 + 2.2)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors="#555555")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8.5, ncol=4)
    ax.set_title(f"E2 - {ylabel} theo quy (train W0, khong cap nhat) [{subset}]",
                 fontsize=10, loc="left", pad=22)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.RESULTS))
    ap.add_argument("--locked", action="store_true", help="tong hop cac file *_locked")
    a = ap.parse_args()
    out = Path(a.out)
    files = sorted((out / "scores").glob("*_locked.csv.gz" if a.locked else "P*_s[0-9].csv.gz"))
    files = [f for f in files if a.locked or not f.name.endswith("_locked.csv.gz")]
    if not files:
        sys.exit(f"khong thay file diem trong {out / 'scores'}")
    rows = [r for f in files for r in score_metrics(f)]
    L = pd.DataFrame(rows)
    tag = "_locked" if a.locked else ""
    L.to_csv(out / f"metrics_long{tag}.csv", index=False)

    T1 = table_e1(L)
    T1.to_csv(out / f"table_e1{tag}.csv", index=False)
    (out / f"table_e1{tag}.md").write_text(to_md(T1), encoding="utf-8")

    PQ = per_quarter(L)
    PQ.to_csv(out / f"e2_per_quarter{tag}.csv", index=False)
    TA = table_aut(PQ)
    TA.to_csv(out / f"table_e2_aut{tag}.csv", index=False)
    (out / f"table_e2_aut{tag}.md").write_text(to_md(TA), encoding="utf-8")

    for subset in ("all", "strict"):
        if (PQ.subset == subset).any():
            plot_curves(PQ, "tpr1", "TPR @ FPR 1%", subset, out / f"fig_e2_tpr1_{subset}{tag}.png")
            plot_curves(PQ, "auc", "ROC-AUC", subset, out / f"fig_e2_auc_{subset}{tag}.png")
            plot_curves(PQ, "f1", "F1", subset, out / f"fig_e2_f1_{subset}{tag}.png")

    pd.set_option("display.width", 200)
    print(T1[T1.subset == "all"].drop(columns="subset").to_string(index=False))
    print()
    print(TA.to_string(index=False))
    print(f"\nDa ghi ket qua vao {out}")


if __name__ == "__main__":
    main()
