"""Tao thu muc release/ de cong bo cung repository (ban tai lap benchmark).

  python make_release.py

Ghi:
  release/benchmark.csv.gz      moi URL: url_norm, etld1, quarter, label, split, near_dup_train
  release/adv_*.csv.gz          cac tap doi khang co dinh (chinh, manh, tap khoa, OpenPhish) - sao chep nguyen
  release/ext_openphish.csv.gz  nguon ngoai OpenPhish (chi danh gia)
  release/SHA256SUMS            kiem tra toan ven
"""
import hashlib
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments"))
import exp_config as C  # noqa: E402

KEEP = ["url_norm", "etld1", "quarter", "label", "split", "near_dup_train"]


def main():
    src = Path(C.DATA_FILE)
    out = ROOT / "release"
    out.mkdir(exist_ok=True)
    df = pd.read_csv(src, low_memory=False)
    miss = [c for c in KEEP if c not in df.columns]
    if miss:
        sys.exit(f"thieu cot {miss} trong {src.name}")
    df[KEEP].to_csv(out / "benchmark.csv.gz", index=False, compression="gzip")
    print(f"benchmark.csv.gz: {len(df):,} URL")
    stem = src.name.replace(".csv.gz", "")
    extra = sorted(src.parent.glob(f"adv_{stem}*.csv.gz")) + sorted(src.parent.glob("*ext_openphish*.csv.gz"))
    extra = [f for f in extra if "_adaptive_" not in f.name]      # tap ung vien E7: lon, sinh lai duoc
    aud = src.parent / f"audit_{stem}.txt"
    if aud.exists():
        shutil.copy2(aud, out / aud.name)
        print(f"sao chep {aud.name}")
    for f in extra:
        shutil.copy2(f, out / f.name)
        print(f"sao chep {f.name}")
    lines = []
    big = [f.name for f in out.glob("*.csv.gz") if f.stat().st_size > 95 * 2 ** 20]
    if big:
        print("CANH BAO: file > 95 MB, GitHub khong nhan qua git (gioi han 100 MB) -> dua len GitHub Release:", big)
    for f in sorted(out.glob("*.csv.gz")):
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print("Da ghi release/ va SHA256SUMS")


if __name__ == "__main__":
    main()
