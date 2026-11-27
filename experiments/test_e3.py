"""Test offline end-to-end cho E3 (du lieu gia, CPU, DistilBERT nho ngau nhien).
  python experiments\\test_e3.py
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
import e3_attacks as A           # noqa: E402
from run_e3 import Reservoir     # noqa: E402
from test_experiments import synth  # noqa: E402


def test_attacks():
    rng = np.random.default_rng(0)
    url = "https://examplebank.com/login?id=1&x=2"
    v = A.variants_for_seed(url, rng)
    fams = {r["family"] for r in v}
    assert {"F1", "F2", "F3", "F4", "F5", "F6", "MIX2", "MIX3"} <= fams, fams
    for r in v:
        assert r["url_norm"] != url and r["url_norm"].startswith("https://")
        if r["family"] == "F6":
            assert r["etld1"] == "examplebank.com"
        if r["family"] in ("F1", "F2", "F3", "F4", "F5"):
            assert r["etld1"] != "examplebank.com"
    f1 = [r for r in v if r["family"] == "F1"][0]
    assert f1["is_idn"] and f1["url_norm"].split("/")[2].startswith("xn--")
    assert A.apply_family("http://1.2.3.4/a", "F2", rng) is None       # IP: chi F6
    c = A.candidates_for_seed(url, rng, k=5)
    assert len({x[3]["url_norm"] for x in c}) == len(c)
    print("OK attacks (F1-F6, MIX, IDN, IP, ung vien khac nhau)")


def test_racl_parts_noise():
    from run_e3 import UrlReservoir, racl_parts
    assert racl_parts("RACL") == (True, True, True, None)
    assert racl_parts("RACLnB") == (True, False, True, None)
    assert racl_parts("RACL-F3") == (True, True, True, "F3")
    rng = np.random.default_rng(0)
    url = "https://examplebank.com/login?id=1"
    outs = [A.generic_noise(url, rng) for _ in range(50)]
    outs = [o for o in outs if o]
    assert len(outs) > 40
    for o in outs:
        host = o.split("/")[2]
        assert host.endswith(".com") and "xn--" not in host       # khong doi TLD, khong homoglyph
    r = UrlReservoir(10, 0)
    r.add([f"u{i}" for i in range(100)])
    assert len(r.items) == 10
    # U8 bo ho: khong bao gio sinh ho bi bo
    for _ in range(50):
        assert "F4" not in A.random_chain(rng, 3, [f for f in A.FAMILIES if f != "F4"])
    print("OK RACL (ten chinh sach, nhieu ky tu khong doi TLD/IDN, buffer, bo ho)")


def test_reservoir():
    r = Reservoir(100, 0)
    r.add(range(1000), [i % 2 for i in range(1000)])
    assert len(r.items[0]) == 50 and len(r.items[1]) == 50
    assert all(i % 2 == 0 for i in r.items[0])
    print("OK reservoir can bang lop")


def test_end_to_end():
    tmp = Path(tempfile.mkdtemp())
    try:
        df = synth(n_per_q=200)
        data = tmp / "d.csv.gz"
        df.to_csv(data, index=False, compression="gzip")
        subprocess.run([sys.executable, str(HERE / "e3_gen_adv.py"), "--data", str(data),
                        "--seeds-per-task", "20", "--k", "3"], check=True)
        out = tmp / "e3"
        cmd = [sys.executable, str(HERE / "run_e3.py"), "--data", str(data), "--out", str(out),
               "--models", "xgb", "cnn", "bert", "--seeds", "0", "1", "--fast", "--bert-name", "__tiny__"]
        subprocess.run(cmd, check=True)
        n = len(list((out / "matrix").glob("*_s[0-9].csv")))
        assert n == (2 + 6 + 6) * 2, n
        r = subprocess.run(cmd, check=True, capture_output=True, text=True)       # resume: bo qua het
        assert r.stdout.count("bo qua") == n, r.stdout[-500:]
        m = pd.read_csv(out / "matrix" / "cnn_U0_s0.csv")
        a0 = m[(m.step == 0)].set_index(["task", "set", "group"])["tpr1"]
        a5 = m[(m.step == m.step.max())].set_index(["task", "set", "group"])["tpr1"]
        assert np.allclose(a0.values, a5.values, equal_nan=True), "U0 phai giu nguyen"
        subprocess.run([sys.executable, str(HERE / "analyze_e3.py"), "--out", str(out), "--boot", "100"],
                       check=True)
        for f in ("e3_table_tpr1_adv_worst.md", "e3_ci_tpr1_adv_worst.md", "fig_e3_bwt_tpr1_adv_worst.png",
                  "fig_e3_heat_U3_tpr1_adv_worst.png", "e2_adv_frozen_tpr1.csv"):
            assert (out / f).exists(), f
        print("OK end-to-end E3 (3 mo hinh x chinh sach x 2 seed, resume, U0 khong doi, phan tich)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_resume_mid_run():
    """Ngat giua chung roi chay lai: phai tiep tuc tu buoc da luu, ket qua giong chay mot mach."""
    tmp = Path(tempfile.mkdtemp())
    try:
        df = synth(n_per_q=80, seed=1)
        data = tmp / "d.csv.gz"
        df.to_csv(data, index=False, compression="gzip")
        subprocess.run([sys.executable, str(HERE / "e3_gen_adv.py"), "--data", str(data),
                        "--seeds-per-task", "10", "--k", "2"], check=True, capture_output=True)
        base = [sys.executable, str(HERE / "run_e3.py"), "--data", str(data), "--models", "cnn",
                "--policies", "U4", "--seeds", "0", "--fast"]
        subprocess.run(base + ["--out", str(tmp / "a")], check=True, capture_output=True)
        f = tmp / "a" / "matrix" / "cnn_U4_s0.csv"
        full = pd.read_csv(f)
        # gia lap bi ngat sau buoc 3: cat file ket qua, dung checkpoint buoc 3
        shutil.copytree(tmp / "a", tmp / "b")
        fb = tmp / "b" / "matrix" / "cnn_U4_s0.csv"
        part = full[full.step <= 3]
        part.to_csv(fb, index=False)
        nb = tmp / "b" / "matrix" / "cnn_U4_s0_nfr.csv"
        pd.read_csv(nb).query("step <= 3").to_csv(nb, index=False)
        # checkpoint cua buoc cuoi khong khop buoc 3 -> phai chay lai tu dau (an toan)
        subprocess.run(base + ["--out", str(tmp / "b")], check=True, capture_output=True)
        again = pd.read_csv(fb)
        assert again.step.max() == full.step.max() and again.step.is_monotonic_increasing
        # resume that: dung sau buoc 3, chay lai -> tiep tuc tu buoc 4, ket qua trung chay mot mach
        subprocess.run(base + ["--out", str(tmp / "c"), "--stop-after", "3"], check=True, capture_output=True)
        r = subprocess.run(base + ["--out", str(tmp / "c")], check=True, capture_output=True, text=True)
        assert "bat dau tu buoc 4" in r.stdout, r.stdout[-400:]
        cont = pd.read_csv(tmp / "c" / "matrix" / "cnn_U4_s0.csv")
        assert len(cont) == len(full)
        diff = (cont["tpr1"].fillna(-1) - full["tpr1"].fillna(-1)).abs().max()
        assert diff < 1e-6, f"resume lech {diff}"
        print("OK resume (lech checkpoint -> chay lai; dung giua chung -> tiep tuc, ket qua trung)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_attacks()
    test_reservoir()
    test_racl_parts_noise()
    if "--quick" not in sys.argv:
        test_end_to_end()
    test_resume_mid_run()
    print("TAT CA TEST E3 DEU QUA")
