"""C2: so sanh P2 voi W0 = 2020Q1-Q2 (mac dinh) va W0 = ca nam 2020, tren CUNG cac quy test 2021Q1-2026Q1.

  python experiments\\compare_w0.py --a results\\e1_e2 --b results\\e1_e2_w0full
Can chay analyze_e1_e2.py cho ca hai thu muc truoc (de co metrics_long.csv).
Dau ra: <b>/compare_w0.csv va .md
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
from analyze_e1_e2 import MODEL_LABEL, MODEL_ORDER, to_md  # noqa: E402

QPAT = re.compile(r"^\d{4}Q[1-4]$")


def summarize(L: pd.DataFrame, quarters: list[str], tag: str) -> pd.DataFrame:
    L = L[(L.protocol == "P2") & (L.subset == "all")]
    rows = []
    for m in MODEL_ORDER:
        g = L[L.model == m]
        if g.empty:
            continue
        w0 = g[g.set == "W0"]
        q = g[g.set.isin(quarters)].groupby("set")[["tpr@0.01", "auc", "f1"]].mean().reindex(quarters)
        rows.append({"model": MODEL_LABEL[m], "W0": tag, "seeds": g.seed.nunique(),
                     "TPR@1% in-time": w0["tpr@0.01"].mean(),
                     "TPR@1% future (mean q)": q["tpr@0.01"].mean(),
                     "AUT(TPR@1%)": X.aut(q["tpr@0.01"].to_numpy()),
                     "AUT(F1)": X.aut(q["f1"].to_numpy()),
                     "AUT(AUC)": X.aut(q["auc"].to_numpy())})
    R = pd.DataFrame(rows)
    R["drop in-time→future"] = R["TPR@1% future (mean q)"] - R["TPR@1% in-time"]
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=str(C.RESULTS), help="ket qua W0 mac dinh (2020Q1-Q2)")
    ap.add_argument("--b", default=str(C.RESULTS.parent / "e1_e2_w0full"), help="ket qua W0 ca nam 2020")
    a = ap.parse_args()
    La = pd.read_csv(Path(a.a) / "metrics_long.csv")
    Lb = pd.read_csv(Path(a.b) / "metrics_long.csv")
    qa = {s for s in La.set if QPAT.match(str(s)) and s not in C.LOCKED}
    qb = {s for s in Lb.set if QPAT.match(str(s)) and s not in C.LOCKED}
    common = sorted(qa & qb)
    if not common:
        sys.exit("khong co quy test chung")
    R = pd.concat([summarize(La, common, "2020Q1-Q2"), summarize(Lb, common, "2020Q1-Q4")])
    R = R.sort_values(["model", "W0"]).round(3)
    out = Path(a.b)
    R.to_csv(out / "compare_w0.csv", index=False)
    (out / "compare_w0.md").write_text(
        f"Quy test chung: {common[0]}-{common[-1]} ({len(common)} quy)\n\n" + to_md(R), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(f"Quy test chung: {common[0]}-{common[-1]} ({len(common)} quy)")
    print(R.to_string(index=False))
    print(f"\nDa ghi {out / 'compare_w0.md'}")


if __name__ == "__main__":
    main()
