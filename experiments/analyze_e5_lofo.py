"""E5a - Bo ra mot ho tan cong (leave-one-family-out) cho huan luyen doi khang khi cap nhat.

  python experiments\\analyze_e5_lofo.py                 (AUC, chi so chinh)
  python experiments\\analyze_e5_lofo.py --metric tpr1

Can cac lan chay E3: U0, U3, U8 va U8-F1..U8-F6 (run_e3.py --policies U8-F1 ... U8-F6).
Neu co RACL va RACL-F1..F6, bang them cot cho RACL-URL tren ho chua thay (recovery RACL).
Chi nen doc recovery o cac ho co 'U8 gain' >= 0.02 (U8 thuc su giup khi da thay ho).
Voi moi ho Fk, so sanh tren CHINH ho Fk cua tap doi khang transfer:
  U3      : khong huan luyen doi khang
  U8      : huan luyen doi khang co Fk (ho da thay)
  U8-Fk   : huan luyen doi khang KHONG co Fk (ho chua thay)
  recovery = (AUTadv[U8-Fk] - AUTadv[U3]) / (AUTadv[U8] - AUTadv[U3])
             1 = khai quat hoan toan sang ho chua thay, 0 = khong hon gi U3.
Dau ra (results/e3/): e5_lofo_<metric>.csv/.md, fig_e5_lofo_<metric>.png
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
from analyze_e1_e2 import to_md  # noqa: E402
from analyze_e3 import MODEL_LABEL, matrices, summarize  # noqa: E402

FAMS = ["F1", "F2", "F3", "F4", "F5", "F6"]
FAM_LABEL = {"F1": "F1 homoglyph", "F2": "F2 typo", "F3": "F3 combo", "F4": "F4 subdomain",
             "F5": "F5 TLD", "F6": "F6 path"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.RESULTS.parent / "e3"))
    ap.add_argument("--metric", default="auc", choices=["auc", "tpr1"])
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out)
    files = sorted((out / "matrix").glob("*_s[0-9].csv"))
    L = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    L = L[L["policy"].isin(["U0", "U3", "U8", "RACL"] + [f"U8-{f}" for f in FAMS] + [f"RACL-{f}" for f in FAMS])]
    nfr = pd.DataFrame(columns=["model", "policy", "seed", "nfr_clean", "nfr_adv"])
    rows, ci_rows = [], []
    for fam in FAMS:
        if not (L["policy"] == f"U8-{fam}").any():
            continue
        M = matrices(L[L["policy"].isin(["U0", "U3", "U8", f"U8-{fam}", "RACL", f"RACL-{fam}"])],
                     a.metric, "adv", fam)
        if not M:
            continue
        S, CI = summarize(M, nfr, a.boot)
        S["family"], CI["family"] = fam, fam
        rows.append(S)
        ci_rows.append(CI)
    if not rows:
        sys.exit("chua co lan chay U8-Fk nao xong. Chay: python experiments\\run_e3.py --models bert cnn "
                 "--policies U8-F1 U8-F2 U8-F3 U8-F4 U8-F5 U8-F6")
    S = pd.concat(rows, ignore_index=True)
    CI = pd.concat(ci_rows, ignore_index=True)
    S["role"] = S["policy"].map(lambda p: "U3 (khong AT)" if p.startswith("U3") else
                                "U0" if p.startswith("U0") else
                                "U8 (ho da thay)" if p == "U8 adv. FT" else
                                "RACL (ho da thay)" if p == "RACL-URL" else
                                "RACL bo ho (chua thay)" if p.startswith("RACL bo") else "U8 bo ho (chua thay)")
    tab = []
    for (fam, model), g in S.groupby(["family", "model"], sort=False):
        get = {r: g[g.role == r].iloc[0] for r in g.role}
        if not {"U3 (khong AT)", "U8 (ho da thay)", "U8 bo ho (chua thay)"} <= set(get):
            continue
        u3, u8, lo = get["U3 (khong AT)"], get["U8 (ho da thay)"], get["U8 bo ho (chua thay)"]
        denom = u8["AUT_adv"] - u3["AUT_adv"]
        ci = CI[(CI.family == fam) & (CI.model == model)]

        def cif(pol, met):
            r = ci[(ci.policy == pol) & (ci.metric == met)]
            return f"{r['mean'].iloc[0]:+.3f} [{r['lo'].iloc[0]:+.3f}; {r['hi'].iloc[0]:+.3f}]" if len(r) else "-"
        rc, rlo = get.get("RACL (ho da thay)"), get.get("RACL bo ho (chua thay)")
        extra = {}
        if rc is not None:
            extra["AUT adv RACL"] = round(rc["AUT_adv"], 3)
        if rlo is not None:
            extra.update({"AUT adv RACL bo ho": round(rlo["AUT_adv"], 3),
                          "recovery RACL": round((rlo["AUT_adv"] - u3["AUT_adv"]) / denom, 2)
                          if abs(denom) > 1e-6 else np.nan,
                          "RF RACL bo ho": round(rlo["RF"], 3),
                          "ΔBWT RACL bo ho": cif(rlo["policy"], "dBWT")})
        tab.append({
            "ho": FAM_LABEL[fam], "model": model, "seeds": int(lo["seeds"]),
            "AUT adv U3": round(u3["AUT_adv"], 3), "AUT adv U8": round(u8["AUT_adv"], 3),
            "AUT adv U8 bo ho": round(lo["AUT_adv"], 3),
            "recovery": round((lo["AUT_adv"] - u3["AUT_adv"]) / denom, 2) if abs(denom) > 1e-6 else np.nan,
            "RF U3": round(u3["RF"], 3), "RF U8": round(u8["RF"], 3), "RF U8 bo ho": round(lo["RF"], 3),
            "ΔBWT U8": cif(u8["policy"], "dBWT"), "ΔBWT U8 bo ho": cif(lo["policy"], "dBWT"),
            "U8 gain": round(denom, 3), **extra})
    T = pd.DataFrame(tab)
    T.to_csv(out / f"e5_lofo_{a.metric}.csv", index=False)
    (out / f"e5_lofo_{a.metric}.md").write_text(to_md(T), encoding="utf-8")
    plot(T, out / f"fig_e5_lofo_{a.metric}.png", a.metric)
    pd.set_option("display.width", 250)
    print(T.to_string(index=False))
    print(f"\nDa ghi e5_lofo_{a.metric}.md vao {out}")


def plot(T, path, metric):
    """Moi ho: AUT adv cua U3, U8 bo ho, U8 (dot plot, 3 diem tren 1 hang)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if T.empty:
        return
    models = list(dict.fromkeys(T["model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.6), dpi=150, squeeze=False)
    series = [("AUT adv U3", "U3 – không huấn luyện đối kháng", "#2a78d6"),
              ("AUT adv U8 bo ho", "U8 bỏ họ (họ chưa thấy)", "#eb6834"),
              ("AUT adv U8", "U8 (họ đã thấy)", "#1baf7a")]
    if "AUT adv RACL bo ho" in T.columns:
        series.insert(2, ("AUT adv RACL bo ho", "RACL-URL bỏ họ (họ chưa thấy)", "#eda100"))
    for ax, model in zip(axes[0], models):
        g = T[T.model == model].reset_index(drop=True)
        y = np.arange(len(g))
        for col, lab, c in series:
            if col in g:
                ax.plot(g[col], y, "o", ms=7, color=c, label=lab, markeredgecolor="white", zorder=3)
        for i, r in g.iterrows():
            ax.plot([r["AUT adv U3"], r["AUT adv U8"]], [i, i], color="#cccccc", lw=2, zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels(g["ho"], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(model, fontsize=9, loc="left")
        ax.set_xlabel(f"AUT trên tập đối kháng của họ đó ({'AUC' if metric == 'auc' else 'TPR@1%'})", fontsize=8)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0][0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
