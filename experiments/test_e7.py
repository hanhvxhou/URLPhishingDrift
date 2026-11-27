"""Test offline end-to-end cho E7 (tan cong thich nghi tren tap khoa), du lieu gia, CPU.
  python experiments\\test_e7.py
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
        run([HERE / "run_e3.py", "--data", data, "--out", e3, "--models", "xgb", "cnn", "--policies", "U0", "U3",
             "U8", "--seeds", "0", "--fast"])
        run([HERE / "e3_locked_eval.py", "--data", data, "--out", e3, "--seeds-per-quarter", "10", "--k", "3"])
        e7 = tmp / "e7"
        out = run([HERE / "e7_adaptive.py", "--data", data, "--e3", e3, "--out", e7, "--k", "4", "--k2", "2"])
        L = pd.read_csv(e7 / "adaptive_long.csv")
        assert {("cnn", "U0"), ("cnn", "U3"), ("cnn", "U8"), ("xgb", "U0")} <= set(zip(L.model, L.policy)), out[-1500:]
        for c in ("auc_w_transfer", "auc_w_adapt1", "auc_w_adapt2", "asr_adapt2"):
            assert L[c].notna().all(), c
        # tan cong thich nghi chon theo diem cua chinh muc tieu -> khong the yeu hon vong truoc
        assert (L["auc_w_adapt2"] <= L["auc_w_adapt1"] + 1e-12).all()
        assert (L["tpr1_w_adapt2"] <= L["tpr1_w_adapt1"] + 1e-12).all()
        print(L[["model", "policy", "auc_w_transfer", "auc_w_adapt1", "auc_w_adapt2", "asr_adapt2",
                 "queries_per_seed"]].to_string(index=False))
        assert (tmp / "adv_d_locked_adaptive_k4.csv.gz").exists()
        # chay lai: dung lai tap ung vien vong 1, ket qua y het (tat dinh)
        run([HERE / "e7_adaptive.py", "--data", data, "--e3", e3, "--out", e7, "--k", "4", "--k2", "2"])
        L2 = pd.read_csv(e7 / "adaptive_long.csv")
        pd.testing.assert_frame_equal(L.reset_index(drop=True), L2.reset_index(drop=True), atol=1e-6)
        assert "E7" in (e7 / "adaptive_eval.md").read_text(encoding="utf-8")
        print("TAT CA KIEM TRA E7 DEU DAT")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
