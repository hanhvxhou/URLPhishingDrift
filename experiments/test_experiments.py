"""Test offline end-to-end cho E1/E2 tren du lieu gia (khong can mang, khong can GPU).
  python experiments\\test_experiments.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp_data as D            # noqa: E402
import exp_metrics as X         # noqa: E402


def synth(n_per_q=300, seed=0):
    rng = np.random.default_rng(seed)
    qs = [f"{y}Q{q}" for y in (2020, 2021) for q in (1, 2, 3, 4)] + ["2026Q2", "2026Q3"]
    rows = []
    for qi, q in enumerate(qs):
        for i in range(n_per_q):
            lab = int(rng.random() < 0.5)
            dom = f"{'phx' if lab else 'site'}{rng.integers(0, 80)}{'-login' if lab and rng.random() < 0.6 - 0.04 * qi else ''}.{'xyz' if lab and rng.random() < .5 else 'com'}"
            path = f"/acc/{rng.integers(0, 10**6):x}/verify" if lab else ("/" if rng.random() < .5 else "/news/item")
            url = f"https://{dom}{path}"
            split = rng.choice(["train", "val", "heldout"], p=[.7, .1, .2])
            if q in ("2026Q2", "2026Q3"):
                split = rng.choice(["locked_heldout", "locked_seen"])
            rows.append(dict(url_norm=url, label=lab, quarter=q, split=split,
                             near_dup_train=bool(rng.random() < .1), skeleton=url.replace("0", "D"),
                             etld1=dom, host_ascii=dom, tld=dom.rsplit(".", 1)[1],
                             length=len(url), path_depth=path.strip("/").count("/") + (path != "/"),
                             is_ip=False, is_idn=False, has_userinfo=False))
    return pd.DataFrame(rows)


def test_metrics():
    y = np.array([0] * 1000 + [1] * 100)
    s = np.r_[np.linspace(0, 1, 1000), np.full(100, 2.0)]
    t = X.thr_at_fpr(y, s, 0.01)
    assert abs((s[y == 0] > t).mean() - 0.01) < 0.002
    r = X.evaluate(y, s, {"fpr0.01": t, "f1": X.thr_best_f1(y, s)})
    assert r["tpr@0.01"] == 1.0 and r["f1"] == 1.0
    assert abs(X.aut([1, 1, 1]) - 1) < 1e-9 and abs(X.aut([1, 0]) - 0.5) < 1e-9
    print("OK metrics")


def test_protocols(df):
    df = df.reset_index(drop=True)
    df["row_id"] = np.arange(len(df))
    P = D.protocols(df, 0)
    tr, va, te = P["P2"]
    assert set(tr.quarter) <= {"2020Q1", "2020Q2"} and set(tr.split) == {"train"}
    assert not any(k in ("2026Q2", "2026Q3") for k in te), "locked bi lo"
    for k, v in te.items():
        assert set(v.split) <= {"heldout"}
    for name in ("P0", "P1"):
        tr, va, te = P[name]
        ids = [set(tr.row_id), set(va.row_id), set(te["all"].row_id)]
        assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
        assert not set(pd.concat([tr, va, te["all"]]).quarter) & {"2026Q2", "2026Q3"}
    P = D.protocols(df, 0, include_locked=True)
    assert "2026Q2" in P["P2"][2]
    print("OK protocols (khong chong lan, khong lo tap khoa)")


def test_end_to_end(df):
    tmp = Path(tempfile.mkdtemp())
    try:
        data = tmp / "d.csv.gz"
        df.to_csv(data, index=False, compression="gzip")
        out = tmp / "res"
        cmd = [sys.executable, str(HERE / "run_e1_e2.py"), "--data", str(data), "--out", str(out),
               "--seeds", "0", "1", "--fast", "--bert-name", "__tiny__"]
        subprocess.run(cmd, check=True)
        n = len(list((out / "scores").glob("*.csv.gz")))
        assert n == 4 * 3 * 2, n
        subprocess.run(cmd, check=True)          # resume: phai bo qua het
        subprocess.run([sys.executable, str(HERE / "analyze_e1_e2.py"), "--out", str(out)], check=True)
        for f in ("table_e1.md", "table_e2_aut.md", "e2_per_quarter.csv", "fig_e2_tpr1_all.png",
                  "fig_e2_auc_strict.png"):
            assert (out / f).exists(), f
        print("OK end-to-end (4 mo hinh x 3 giao thuc x 2 seed, resume, phan tich)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    df = synth()
    test_metrics()
    test_protocols(df)
    test_end_to_end(df)
    print("TAT CA TEST DEU QUA")
