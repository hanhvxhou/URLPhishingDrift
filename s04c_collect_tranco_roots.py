"""Buoc 4c - Benign dang TRANG CHU tu danh sach Tranco cua tung quy (top 1 trieu).

Ly do: phishing (vd JPCERT/CC) phan lon la URL chi co domain ("https://xxx.com/"), con benign tu
Common Crawl (4/4b) phan lon la trang sau, dai. Neu khong bu, mo hinh hoc shortcut "co path,
dai => benign". Buoc nay tao benign trang chu tu nhieu domain va nhieu tang thu hang, de buoc 5
co the lay mau benign KHOP CAU TRUC voi phishing.

Moi quy: danh sach Tranco ngay dau quy (lay tu cache cua buoc 3, khong tai lai neu da co),
lay mau deu theo 4 tang thu hang (1-1k, 1k-10k, 10k-100k, 100k-1M), moi domain 1 URL
"https://<domain>/" hoac "https://www.<domain>/" (ti le www = TROOT_WWW_RATIO).
Ket qua: data/raw/tranco_roots/<quy>.jsonl  (cung dinh dang 4/4b: url, timestamp, domain, quarter)
"""
from __future__ import annotations

import random
import sys
from datetime import timedelta

import config
from common import all_quarters, get_logger, quarter_bounds, write_jsonl

log = get_logger("s04c_tranco_roots")
OUT = config.RAW / "tranco_roots"
TIERS = [(1, 1_000), (1_000, 10_000), (10_000, 100_000), (100_000, 1_000_000)]


def fetch_full_list(day):
    from tranco import Tranco
    config.TRANCO_CACHE.mkdir(parents=True, exist_ok=True)
    t = Tranco(cache=True, cache_dir=str(config.TRANCO_CACHE))
    for k in range(8):
        d = (day + timedelta(days=k)).isoformat()
        try:
            return d, t.list(date=d).top(1_000_000)
        except Exception as e:  # thu vien nem nhieu loai loi
            log.warning("Khong lay duoc Tranco %s: %s", d, e)
    raise RuntimeError(f"Khong co danh sach Tranco quanh {day}")


def sample_roots(domains: list[str], q: str, n: int) -> list[dict]:
    rng = random.Random(f"{config.RANDOM_SEED}-roots-{q}")
    per_tier = n // len(TIERS)
    start = quarter_bounds(q)[0].strftime("%Y%m%d") + "000000"
    rows = []
    for lo, hi in TIERS:
        pool = domains[lo - 1:hi]
        for dom in rng.sample(pool, min(per_tier, len(pool))):
            host = f"www.{dom}" if rng.random() < config.TROOT_WWW_RATIO else dom
            rows.append({"url": f"https://{host}/", "timestamp": start, "domain": dom,
                         "crawl": "tranco-root", "quarter": q})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for q in all_quarters():
        path = OUT / f"{q}.jsonl"
        if path.exists():
            continue
        used, doms = fetch_full_list(quarter_bounds(q)[0])
        rows = sample_roots(doms, q, config.TROOT_PER_QUARTER)
        write_jsonl(path, rows)
        log.info("%s: %d trang chu tu Tranco ngay %s", q, len(rows), used)


if __name__ == "__main__":
    main()
    sys.exit(0)
