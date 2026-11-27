"""Buoc 3 - Lay danh sach Tranco ngay dau moi quy va tao tap domain benign on dinh.

Tap on dinh = cac domain nam trong top-N cua MOI danh sach quy (Q1/2020..Q3/2026).
Ly do: thanh phan nguon cua Tranco da doi (Farsight 05/2022; CrUX, Radar 08/2023; bo Alexa),
giu tap domain co dinh de drift ben benign khong do doi nguon.

Ket qua: data/raw/tranco/<quy>.txt  va  data/raw/tranco/stable_domains.txt
"""
from __future__ import annotations

import sys
from datetime import timedelta

from tranco import Tranco

import config
from common import all_quarters, get_logger, quarter_bounds

log = get_logger("s03_tranco")
OUT = config.RAW / "tranco"


def fetch_list(t: Tranco, day):
    # Danh sach cua mot ngay co the thieu; thu lui toi 7 ngay.
    for k in range(8):
        d = (day + timedelta(days=k)).isoformat()
        try:
            return d, t.list(date=d).top(config.TRANCO_TOP_N)
        except Exception as e:  # thu vien nem nhieu loai loi khac nhau
            log.warning("Khong lay duoc Tranco %s: %s", d, e)
    raise RuntimeError(f"Khong co danh sach Tranco quanh {day}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config.TRANCO_CACHE.mkdir(parents=True, exist_ok=True)
    t = Tranco(cache=True, cache_dir=str(config.TRANCO_CACHE))
    stable = None
    for q in all_quarters():
        path = OUT / f"{q}.txt"
        if path.exists():
            doms = path.read_text(encoding="utf-8").split()
        else:
            used, doms = fetch_list(t, quarter_bounds(q)[0])
            path.write_text("\n".join(doms), encoding="utf-8")
            log.info("%s: Tranco ngay %s, %d domain", q, used, len(doms))
        stable = set(doms) if stable is None else stable & set(doms)
    (OUT / "stable_domains.txt").write_text("\n".join(sorted(stable)), encoding="utf-8")
    log.info("Tap domain on dinh qua %d quy: %d domain", len(all_quarters()), len(stable))
    if len(stable) < 5 * config.CC_DOMAINS_PER_QUARTER:
        log.warning("Tap on dinh nho; can nhac tang TRANCO_TOP_N trong config.py")


if __name__ == "__main__":
    main()
    sys.exit(0)
