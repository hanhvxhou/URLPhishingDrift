"""Hinh va bang ban cuoi cho bai bao (mot kieu thong nhat, PDF + PNG 300 dpi, bang LaTeX).

  python experiments\\make_figures.py
Doc ket qua co san (khong train lai):
  results\\e1_e2\\metrics_long.csv, e2_per_quarter.csv          -> Hinh 1, 2; Bang 2
  results\\e3\\matrix\\*.csv, e3_ci_auc_adv_worst.csv           -> Hinh 3, 4; Bang 3
  results\\e3\\e5_lofo_auc.csv                                  -> Hinh 5
  results\\e3\\locked_eval_long.csv                             -> Hinh 6; Bang 6
Dau ra: results\\figures\\fig*.pdf|png, tables.tex. Thieu file nao thi bo qua hinh do.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):          # console Windows (cp1252) khong in duoc Δ, ±
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_config as C          # noqa: E402

import matplotlib                # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Bang mau phan loai da kiem dinh (thu tu co dinh) + muc chu
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
MODEL = {"formal7": "Formal-7", "xgb": "XGBoost", "cnn": "CNN–BiLSTM", "bert": "DistilBERT"}
MODEL_ORDER = ["formal7", "xgb", "cnn", "bert"]
POL = {"U0": "Frozen (U0)", "U1": "Cumulative retrain (U1)", "U3": "Fine-tune (U3)", "U4": "Replay (U4)",
       "U5": "EWC (U5)", "U8": "Adversarial FT (U8)", "RACL": "RACL-URL", "RACLnB": "RACL-URL w/o distill."}
POL_ORDER = ["U0", "U1", "U3", "U4", "U5", "U8", "RACL", "RACLnB"]
LABEL2POL = {"U0 frozen": "U0", "U1 cumulative": "U1", "U3 fine-tune": "U3", "U4 replay": "U4", "U5 EWC": "U5",
             "U8 adv. FT": "U8", "RACL-URL": "RACL", "RACL không distill (B)": "RACLnB"}
LABEL2MODEL = {"XGBoost": "xgb", "CNN-BiLSTM": "cnn", "DistilBERT": "bert"}
QPAT = re.compile(r"^\d{4}Q[1-4]$")


def style():
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": "#bbbbbb",
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}.pdf/png")


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def figlegend(fig, axes, ncol):
    """Mot legend chung o tren hinh (khong lam lech bo cuc cac truc)."""
    seen = {}
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=ncol, frameon=False)


def dotrows(ax, rows, series, xlabel, xlim=None):
    """Dot plot ngang: rows = nhan hang; series = [(ten, mau, values, (lo, hi)|None)]."""
    y = np.arange(len(rows))
    k = len(series)
    for j, (name, col, vals, err) in enumerate(series):
        off = (j - (k - 1) / 2) * 0.18
        xerr = None if err is None else [np.asarray(vals) - err[0], err[1] - np.asarray(vals)]
        ax.errorbar(vals, y + off, xerr=xerr, fmt="o", ms=5, color=col, ecolor=col, elinewidth=1.5,
                    capsize=0, label=name, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(rows)
    ax.set_ylim(len(rows) - 0.5, -0.5)   # tren xuong duoi; an toan khi sharey
    ax.set_xlabel(xlabel)
    if xlim:
        ax.set_xlim(*xlim)
    grid(ax)


# ----------------------------------------------------------------------------- Hinh 1 + Bang 2 (E1)
def fig_e1(e1, out, tex):
    f = e1 / "metrics_long.csv"
    if not f.exists():
        return
    L = pd.read_csv(f)
    L = L[L.subset == "all"]
    sets = [("P0", "all", "Random split (P0)"), ("P1", "all", "Domain-disjoint (P1)"),
            ("P2", "W0", "Temporal, in-time (P2)"), ("P2", "future", "Temporal, future (P2)")]
    models = [m for m in MODEL_ORDER if m in set(L.model)]
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    series, rows_tex = [], []
    for j, (p, s, lab) in enumerate(sets):
        g = L[(L.protocol == p) & (L.set == s)].groupby("model")["tpr@0.01"]
        mu, sd = g.mean().reindex(models), g.std(ddof=0).reindex(models).fillna(0)
        series.append((lab, PAL[j], mu.values, (mu - sd).values, (mu + sd).values))
    dotrows(ax, [MODEL[m] for m in models], [(n, c, v, (lo, hi)) for n, c, v, lo, hi in series],
            "TPR at 1% FPR (mean ± s.d. over seeds)", (0, 1))
    fig.tight_layout()
    figlegend(fig, [ax], 4)
    save(fig, out, "fig1_e1_protocols")
    # Bang 2
    tex.append(r"% Table 2: E1 - frozen detectors under three protocols (TPR@1% / AUC, mean over seeds)")
    tex.append(r"\begin{tabular}{l" + "c" * len(sets) + "}\n\\toprule")
    tex.append("Detector & " + " & ".join(s[2] for s in sets) + r" \\" + "\n\\midrule")
    for m in models:
        cells = []
        for p, s, _ in sets:
            g = L[(L.protocol == p) & (L.set == s) & (L.model == m)]
            cells.append("--" if g.empty else f"{100 * g['tpr@0.01'].mean():.1f} / {g['auc'].mean():.3f}")
        tex.append(f"{MODEL[m]} & " + " & ".join(cells) + r" \\")
    tex.append("\\bottomrule\n\\end{tabular}\n")


# ----------------------------------------------------------------------------- Hinh 2 (E2)
def fig_e2(e1, out):
    f = e1 / "e2_per_quarter.csv"
    if not f.exists():
        return
    PQ = pd.read_csv(f)
    PQ = PQ[PQ.subset == "all"]
    quarters = sorted(s for s in PQ.set.unique() if QPAT.match(str(s)))
    xs = ["W0"] + quarters
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True)
    for ax, (col, ylab) in zip(axes, (("tpr1", "TPR at 1% FPR"), ("auc", "ROC-AUC"))):
        ends = []
        for j, m in enumerate(MODEL_ORDER):
            d = PQ[PQ.model == m].set_index("set").reindex(xs)
            if d[col].isna().all():
                continue
            x, y = np.arange(len(xs)), d[col].to_numpy()
            ax.plot(x, y, color=PAL[j], lw=1.6, marker="o", ms=2.8, label=MODEL[m])
            sd = d.get(col + "_sd")
            if sd is not None:
                ax.fill_between(x, y - sd.fillna(0), y + sd.fillna(0), color=PAL[j], alpha=0.12, lw=0)
            ends.append([y[-1], m])
        ax.axvline(0.5, color="#999999", lw=0.8, ls=":")
        step = 4
        ax.set_xticks(range(0, len(xs), step))
        ax.set_xticklabels(xs[::step], rotation=45, ha="right")
        ax.set_ylabel(ylab)
        grid(ax, "y")
    fig.tight_layout()
    figlegend(fig, [axes[0]], 4)
    save(fig, out, "fig2_e2_decay")


# ----------------------------------------------------------------------------- Hinh 3 (heatmap E3)
def fig_e3_heat(e3, out):
    files = sorted((e3 / "matrix").glob("*_s[0-9].csv"))
    if not files:
        return
    from analyze_e3 import matrices
    want = [("bert", "U3"), ("bert", "U8"), ("cnn", "U3"), ("cnn", "U8")]
    parts = [pd.read_csv(f) for f in files if (f.stem.split("_")[0], f.stem.split("_")[1]) in want]
    if not parts:
        return
    L = pd.concat(parts, ignore_index=True)
    M = matrices(L, "auc", "adv", "worst")
    pairs = [p for p in want if any(k[:2] == p for k in M)]
    fig, axes = plt.subplots(1, len(pairs), figsize=(1.9 * len(pairs) + 0.9, 2.5), squeeze=False,
                             sharey=True)
    im = None
    for ax, (m, p) in zip(axes[0], pairs):
        mats = [M[k] for k in M if k[:2] == (m, p)]
        tasks = mats[0][0]
        A = np.nanmean(np.stack([x[2] for x in mats]), 0)
        im = ax.imshow(A, cmap="Blues", vmin=0.5, vmax=1.0, aspect="auto")
        ax.set_title(f"{MODEL[m]}\n{POL[p]}", fontsize=7.5, loc="left")
        st = 8
        ax.set_xticks(range(0, len(tasks), st))
        ax.set_xticklabels(tasks[::st], rotation=45, ha="right", fontsize=6.5)
        ax.set_yticks(range(0, len(tasks), st))
        if ax is axes[0][0]:
            ax.set_yticklabels(tasks[::st], fontsize=6.5)
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("Test quarter i", fontsize=7)
        ax.plot([-0.5, len(tasks) - 0.5], [-0.5, len(tasks) - 0.5], color="#999999", lw=0.6, ls=":")
    axes[0][0].set_ylabel("After update t", fontsize=7)
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
    cb.set_label("Worst-case adversarial AUC", fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig3_e3_heatmaps.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  fig3_e3_heatmaps.pdf/png")


# ----------------------------------------------------------------------------- Hinh 4 + Bang 3 (E3)
def fig_e3_forget(e3, out, tex):
    f = e3 / "e3_ci_auc_adv_worst.csv"
    if not f.exists():
        return
    CI = pd.read_csv(f)
    CI["m"] = CI.model.map(LABEL2MODEL)
    CI["p"] = CI.policy.map(LABEL2POL)
    CI = CI.dropna(subset=["m", "p"])
    CI = CI[CI.p != "U0"]
    keys = [(m, p) for m in ("xgb", "cnn", "bert") for p in POL_ORDER
            if ((CI.m == m) & (CI.p == p)).any()]
    rows = [f"{MODEL[m]} · {POL[p]}" for m, p in keys]

    def ser(metric):
        d = CI[CI.metric == metric].set_index(["m", "p"]).reindex(keys)
        return d["mean"].values, (d["lo"].values, d["hi"].values)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.26 * len(keys) + 1.0), sharey=True)
    v, e = ser("F")
    v2, e2 = ser("RF")
    dotrows(axes[0], rows, [("Clean forgetting F", PAL[0], v, e), ("Robust forgetting RF", PAL[1], v2, e2)],
            "Forgetting (AUC, 95% CI)")
    v, e = ser("dBWT")
    dotrows(axes[1], rows, [("ΔBWT = Robust-BWT − BWT", PAL[2], v, e)], "ΔBWT (AUC, 95% CI)")
    axes[1].axvline(0, color="#999999", lw=0.8)
    from matplotlib.ticker import MaxNLocator
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.tight_layout()
    figlegend(fig, axes, 3)
    save(fig, out, "fig4_e3_forgetting")
    # Bang 3
    S = e3 / "e3_summary_auc_adv_worst.csv"
    if S.exists():
        Sm = pd.read_csv(S)
        Sm["m"], Sm["p"] = Sm.model.map(LABEL2MODEL), Sm.policy.map(LABEL2POL)
        tex.append(r"% Table 3: E3/E4 - worst-case AUC, mean over seeds; dBWT with 95% bootstrap CI")
        tex.append("\\begin{tabular}{llcccccc}\n\\toprule")
        tex.append(r"Detector & Policy & AUT & AUT$_{adv}$ & BWT & Robust-BWT & $\Delta$BWT [95\% CI] & RF$-$F \\"
                   + "\n\\midrule")
        for m, p in [(m, p) for m in ("xgb", "cnn", "bert") for p in POL_ORDER]:
            r = Sm[(Sm.m == m) & (Sm.p == p)]
            if r.empty:
                continue
            r = r.iloc[0]
            c = CI[(CI.m == m) & (CI.p == p) & (CI.metric == "dBWT")]
            dci = (f"{r['dBWT']:+.3f} [{c['lo'].iloc[0]:+.3f}, {c['hi'].iloc[0]:+.3f}]" if len(c)
                   else "--")
            tex.append(f"{MODEL[m]} & {POL[p]} & {r['AUT']:.3f} & {r['AUT_adv']:.3f} & {r['BWT']:+.3f} & "
                       f"{r['RBWT']:+.3f} & {dci} & {r['dF']:+.3f} \\\\")
        tex.append("\\bottomrule\n\\end{tabular}\n")


# ----------------------------------------------------------------------------- Hinh 5 (E5a)
def fig_lofo(e3, out):
    f = e3 / "e5_lofo_auc.csv"
    if not f.exists():
        return
    T = pd.read_csv(f)
    if "U8 gain" in T:
        T = T[T["U8 gain"] >= 0.02]
    if T.empty:
        return
    models = list(dict.fromkeys(T.model))
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 0.42 * T.groupby("model").size().max() + 1.2),
                             squeeze=False)
    series = [("AUT adv U3", "Clean updates (U3)", PAL[0]),
              ("AUT adv U8 bo ho", "Adv. FT, family held out", PAL[1]),
              ("AUT adv RACL bo ho", "RACL-URL, family held out", PAL[3]),
              ("AUT adv U8", "Adv. FT, family seen", PAL[2])]
    for ax, m in zip(axes[0], models):
        g = T[T.model == m].reset_index(drop=True)
        ser = [(lab, c, g[col].values, None) for col, lab, c in series if col in g and g[col].notna().any()]
        dotrows(ax, list(g["ho"]), ser, "AUT on that family (worst-case AUC)")
        ax.set_title(MODEL.get(LABEL2MODEL.get(m, m), m), loc="left")
    fig.tight_layout()
    figlegend(fig, axes, 4)
    save(fig, out, "fig5_e5_lofo")


# ----------------------------------------------------------------------------- Hinh 6 + Bang 6 (locked)
def fig_locked(e3, out, tex):
    f = e3 / "locked_eval_long.csv"
    if not f.exists():
        return
    L = pd.read_csv(f)
    L = L[L.quarter == "pooled"]
    models = [m for m in ("xgb", "cnn", "bert") if m in set(L.model)]
    pols = [p for p in POL_ORDER if p in set(L.policy)]
    fig, axes = plt.subplots(1, len(models), figsize=(2.2 * len(models) + 1.4, 2.6), squeeze=False,
                             sharex=True, sharey=True)
    for ax, m in zip(axes[0], models):
        g = L[L.model == m]
        agg = g.groupby("policy")[["tpr1", "tpr1_adv_worst"]].agg(["mean", "std"]).reindex(pols)
        ser = []
        for j, (col, lab) in enumerate((("tpr1", "Clean TPR@1%"), ("tpr1_adv_worst", "Worst-case adv. TPR@1%"))):
            mu, sd = agg[(col, "mean")].values, agg[(col, "std")].fillna(0).values
            ser.append((lab, PAL[j], mu, (mu - sd, mu + sd)))
        dotrows(ax, [POL[p] for p in pols], ser, "", (0, 1))
        ax.set_title(MODEL[m], loc="left")
    for ax in axes[0][1:]:
        ax.tick_params(labelleft=False)
    fig.supxlabel("TPR at 1% FPR, locked quarters 2026Q2–Q3 (mean ± s.d. over seeds)", fontsize=8.5)
    fig.tight_layout()
    figlegend(fig, axes, 2)
    save(fig, out, "fig6_locked")
    tex.append(r"% Table 6: locked quarters 2026Q2-Q3, final models, threshold from 2026Q1 validation")
    tex.append("\\begin{tabular}{llccccc}\n\\toprule")
    tex.append(r"Detector & Policy & AUC & AUC$_{adv}^{worst}$ & TPR@1\% & TPR@1\%$_{adv}^{worst}$ & FPR \\"
               + "\n\\midrule")
    for m in models:
        for p in POL_ORDER:
            g = L[(L.model == m) & (L.policy == p)]
            if g.empty:
                continue
            tex.append(f"{MODEL[m]} & {POL[p]} & {g.auc.mean():.3f} & {g.auc_adv_worst.mean():.3f} & "
                       f"{g.tpr1.mean():.3f} & {g.tpr1_adv_worst.mean():.3f} & {100 * g.fpr1_real.mean():.1f}\\% \\\\")
    tex.append("\\bottomrule\n\\end{tabular}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", default=str(C.RESULTS))
    ap.add_argument("--e3", default=str(C.RESULTS.parent / "e3"))
    ap.add_argument("--out", default=str(C.RESULTS.parent / "figures"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    tex = []
    e1, e3 = Path(a.e1), Path(a.e3)
    fig_e1(e1, out, tex)
    fig_e2(e1, out)
    fig_e3_heat(e3, out)
    fig_e3_forget(e3, out, tex)
    fig_lofo(e3, out)
    fig_locked(e3, out, tex)
    (out / "tables.tex").write_text("\n".join(tex).replace("–", "--").replace("ΔBWT", r"$\Delta$BWT"),
                                    encoding="utf-8")
    print(f"Da ghi hinh va tables.tex vao {out}")


if __name__ == "__main__":
    main()
