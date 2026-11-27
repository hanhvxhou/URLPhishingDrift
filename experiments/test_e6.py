"""Test offline end-to-end cho E6 (nguon ngoai OpenPhish + tan cong manh), du lieu gia, CPU.
  python experiments\\test_e6.py
"""
import gzip
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_experiments import synth  # noqa: E402

PY = sys.executable


def run(args, **kw):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([PY] + [str(x) for x in args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, **kw)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"loi: {args[0]}")
    return r.stdout


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        df = synth(n_per_q=200)
        data = tmp / "d.csv.gz"
        df.to_csv(data, index=False, compression="gzip")
        run([HERE / "e3_gen_adv.py", "--data", data, "--seeds-per-task", "15", "--k", "3"])
        run([HERE / "e3_gen_adv.py", "--data", data, "--k", "4", "--surrogate", "ens", "--tag", "strong"])
        main_adv = pd.read_csv(tmp / "adv_d.csv.gz")
        strong = pd.read_csv(tmp / "adv_d_strong.csv.gz")
        same = (set(map(tuple, main_adv[["task", "seed_row_id"]].drop_duplicates().to_numpy()))
                == set(map(tuple, strong[["task", "seed_row_id"]].drop_duplicates().to_numpy())))
        assert same, "tap manh phai dung CUNG seed voi tap chinh"
        print("OK tap doi khang manh (cung seed, surrogate lexical + CNN)")

        # nguon ngoai gia: domain moi, thoi diem trong cac quy cua du lieu gia
        rng = np.random.default_rng(5)
        qs = {"2021Q1": "2021-02-10", "2021Q2": "2021-05-10", "2021Q3": "2021-08-10", "2021Q4": "2021-11-10",
              "2026Q2": "2026-05-10", "2026Q3": "2026-08-10"}
        fs = tmp / "fs.tsv.gz"
        with gzip.open(fs, "wt") as f:
            for q, d in qs.items():
                for i in range(600):
                    f.write(f"{d}T10:00:00+00:00\thttps://opx{q[-1]}{i}{rng.integers(0, 99)}.top/"
                            f"{'secure/' if rng.random() < .5 else ''}{rng.integers(0, 10**6):x}\n")
        out = run([HERE / "e6_build_external.py", "--data", data, "--firstseen", fs, "--seeds-per-quarter", "10",
                   "--k", "3", "--quarters", *qs])
        ext = pd.read_csv(tmp / "ext_openphish.csv.gz")
        assert len(ext) > 50 and set(ext["label"]) == {1}, out[-800:]
        assert not set(ext["etld1"]) & set(df.loc[df.split.isin(["train", "val"]), "etld1"])
        assert (tmp / "adv_ext_openphish.csv.gz").exists()
        print(f"OK nguon ngoai: {len(ext)} URL, domain-disjoint voi train/val")

        # E6 rerun voi tap bo sung
        e3 = tmp / "e3"
        run([HERE / "run_e3.py", "--data", data, "--out", e3, "--models", "xgb", "cnn", "--policies", "U0", "U1",
             "U3", "U8", "--seeds", "0", "--fast"])
        e6 = tmp / "e6"
        run([HERE / "run_e3.py", "--data", data, "--out", e6, "--models", "xgb", "cnn", "--policies", "U0", "U3",
             "U8", "--seeds", "0", "--fast", "--init-from", e3 / "ckpt",
             "--extra", f"adv_strong={tmp / 'adv_d_strong.csv.gz'}", f"ext={tmp / 'ext_openphish.csv.gz'}",
             f"ext_adv={tmp / 'adv_ext_openphish.csv.gz'}"])
        m = pd.read_csv(e6 / "matrix" / "cnn_U3_s0.csv")
        assert {"adv_strong", "ext", "ext_adv"} <= set(m["set"]), set(m["set"])
        w = m[(m.set == "ext") & (m.group == "all")]
        assert w["auc"].notna().all() and w["task"].isin(qs).all()
        print("OK run_e3 --extra (tap manh + OpenPhish cham diem moi buoc), --init-from")
        run([HERE / "analyze_e3.py", "--out", e6, "--adv-set", "adv_strong", "--boot", "50"])
        run([HERE / "analyze_e3.py", "--out", e6, "--clean-set", "ext", "--adv-set", "ext_adv", "--boot", "50"])
        assert (e6 / "e3_table_auc_adv_strong_worst.md").exists()
        assert (e6 / "e3_table_auc_ext_adv_worst_ext.md").exists()
        print("OK analyze_e3 --adv-set adv_strong / --clean-set ext")

        run([HERE / "e3_locked_eval.py", "--data", data, "--out", e3, "--seeds-per-quarter", "10", "--k", "3"])
        run([HERE / "e6_eval_final.py", "--data", data, "--e3", e3, "--out", e6, "--k", "4"])
        txt = (e6 / "final_eval.md").read_text(encoding="utf-8")
        for key in ("MANH", "OpenPhish", "Formal-7"):
            assert key in txt, key
        L = pd.read_csv(e6 / "final_strong_long.csv")
        assert L["auc_adv_worst"].notna().any()
        print("OK e6_eval_final (tap khoa manh, OpenPhish khoa, theo quy, Formal-7)")
        print("TAT CA KIEM TRA E6 DEU DAT")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
