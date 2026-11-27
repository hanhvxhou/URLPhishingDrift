"""Test offline end-to-end cho E8 (nguong oracle + chi phi cap nhat), du lieu gia, CPU.
  python experiments\\test_e8.py
"""
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_e6 import run  # noqa: E402
from test_experiments import synth  # noqa: E402


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        df = synth(n_per_q=200)
        data = tmp / "d.csv.gz"
        df.to_csv(data, index=False, compression="gzip")
        run([HERE / "e3_gen_adv.py", "--data", data, "--seeds-per-task", "15", "--k", "3"])
        e3 = tmp / "e3"
        run([HERE / "run_e3.py", "--data", data, "--out", e3, "--models", "xgb", "cnn", "--policies", "U0", "U1",
             "U3", "RACL", "--seeds", "0", "--fast"])
        # run_e3 ghi chi phi moi buoc cap nhat
        C = pd.concat([pd.read_csv(f) for f in (e3 / "cost").glob("*.csv")])
        assert set(C["policy"]) >= {"U1", "U3", "RACL"} and "U0" not in set(C["policy"]), set(C["policy"])
        assert (C["update_sec"] > 0).all() and (C["n_fit"] > 0).all()
        assert (C.loc[C.policy == "RACL", "adv_buffer"].iloc[-1] > 0)
        run([HERE / "e3_locked_eval.py", "--data", data, "--out", e3, "--seeds-per-quarter", "10", "--k", "3"])
        e8 = tmp / "e8"
        run([HERE / "e8_oracle_cost.py", "oracle", "--data", data, "--e3", e3, "--out", e8])
        L = pd.read_csv(e8 / "oracle_long.csv")
        assert len(L) >= 5, len(L)
        # nguong oracle: FPR tren benign tap danh gia <= 1%
        assert (L["fpr_oracle"] <= 0.0100001).all(), L["fpr_oracle"].max()
        # cot nguong val khop voi e3_locked_eval
        le = pd.read_csv(e3 / "locked_eval_long.csv")
        le = le[le["quarter"] == "pooled"]
        m = L.merge(le, on=["model", "policy", "seed"])
        assert len(m) == len(L)
        assert (abs(m["tpr_val_thr"] - m["tpr1"]) < 1e-9).all()
        assert (abs(m["fpr_val_thr"] - m["fpr1_real"]) < 1e-9).all()
        assert "ms_per_1k_urls" in (e8 / "inference.md").read_text(encoding="utf-8")
        # do chi phi tren thu muc rieng, khoi dong tu W0 da train
        ec = tmp / "e8_cost"
        run([HERE / "run_e3.py", "--data", data, "--out", ec, "--init-from", e3 / "ckpt", "--models", "cnn",
             "--policies", "U1", "U3", "--seeds", "0", "--fast", "--stop-after", "2"])
        run([HERE / "e8_oracle_cost.py", "cost", "--data", data, "--out", e8, "--cost-dir", ec / "cost"])
        txt = (e8 / "cost.md").read_text(encoding="utf-8")
        assert "est_sec_final_step" in txt and "U1" in txt, txt
        print(txt)
        print("TAT CA KIEM TRA E8 DEU DAT")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
