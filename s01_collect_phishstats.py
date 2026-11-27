"""Buoc 1 - Thu URL phishing tu PhishStats theo tung tuan, 01/2020 -> 09/2026.

Chay trong PyCharm:
  * Lan dau: chay voi tham so  --probe  de kiem tra API (xem cac truong tra ve,
    menh de loc ngay co hoat dong khong, phan trang bat dau tu 0 hay 1).
  * Sau do chay khong tham so. Script tu bo qua cac tuan da thu (co the dung/chay lai).

Ket qua: data/raw/phishstats/<YYYY-MM-DD>.jsonl (moi file 1 tuan, bat dau tu ngay do).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import date, timedelta

import pandas as pd

import config
from common import HttpError, date_windows, get_logger, get_with_retry, make_session, write_jsonl

log = get_logger("s01_phishstats")
OUT = config.RAW / "phishstats"
KEEP_FIELDS = ["id", "url", "date", "score", "host", "domain", "tld", "title",
               "countrycode", "asn", "ip"]


def session():
    headers = {"Accept": "application/json"}
    key = os.environ.get(config.PHISHSTATS_API_KEY_ENV)
    if key:
        headers["X-API-Key"] = key
    return make_session(headers)


def where_clause(start: date, end: date) -> str:
    return config.PHISHSTATS_WHERE.format(start=start.isoformat(), end=end.isoformat())


def fetch_page(s, start: date, end: date, page: int) -> list[dict]:
    params = {"_where": where_clause(start, end), "_sort": "id",
              "_p": page, "_size": config.PHISHSTATS_PAGE_SIZE}
    r = get_with_retry(s, config.PHISHSTATS_API, params=params, logger=log)
    data = r.json()
    if isinstance(data, dict):  # mot so API boc ket qua trong {"data": [...]}
        data = data.get("data") or data.get("results") or []
    return data


def in_window(rec: dict, start: date, end: date) -> bool:
    d = pd.to_datetime(rec.get("date"), utc=True, errors="coerce", format="mixed")
    if pd.isna(d):
        return False
    return start <= d.date() < end


def collect_window(s, start: date, end: date) -> list[dict]:
    seen, rows, page, stale = set(), [], 0, 0
    while True:
        batch = fetch_page(s, start, end, page)
        time.sleep(config.PHISHSTATS_SLEEP)
        if not batch:
            break
        new = [b for b in batch if b.get("id") not in seen]
        if not new:          # trang lap lai (phan trang 1-based hoac het du lieu)
            stale += 1
            if stale >= 2:
                break
            page += 1
            continue
        stale = 0
        outside = [b for b in new if not in_window(b, start, end)]
        if len(outside) > len(new) // 2:
            raise RuntimeError(
                f"API tra ve {len(outside)}/{len(new)} ban ghi ngoai khoang {start}..{end}: "
                "menh de loc ngay khong hoat dong. Chay --probe va sua PHISHSTATS_WHERE trong config.py.")
        for b in new:
            seen.add(b.get("id"))
            if in_window(b, start, end):
                rows.append({k: b.get(k) for k in KEEP_FIELDS})
        if len(batch) < config.PHISHSTATS_PAGE_SIZE:
            break
        if config.PHISHSTATS_MAX_PER_WINDOW and len(rows) >= config.PHISHSTATS_MAX_PER_WINDOW:
            rows = rows[: config.PHISHSTATS_MAX_PER_WINDOW]
            log.info("  dat tran %d ban ghi cho tuan %s", config.PHISHSTATS_MAX_PER_WINDOW, start)
            break
        page += 1
    return rows


def probe():
    s = session()
    log.info("PROBE PhishStats: %s", config.PHISHSTATS_API)
    r = get_with_retry(s, config.PHISHSTATS_API, params={"_sort": "-id", "_size": 3}, logger=log)
    latest = r.json()
    log.info("3 ban ghi moi nhat (kiem tra ten truong):\n%s", latest)
    start, end = date(2020, 1, 6), date(2020, 1, 13)
    for page in (0, 1):
        try:
            b = fetch_page(s, start, end, page)
        except HttpError as e:
            log.error("Loc theo ngay bi tu choi (%s). Thu doi 'gte' -> 'gt' trong PHISHSTATS_WHERE.", e)
            return
        ids = [x.get("id") for x in b[:3]]
        dates = [x.get("date") for x in b[:3]]
        log.info("Trang _p=%d: %d ban ghi, id dau %s, date dau %s", page, len(b), ids, dates)
    ok = b and all(in_window(x, start, end) for x in b)
    log.info("Loc ngay %s. Neu so ban ghi 2020 = 0, hay gui email xin du lieu lich su "
             "(xem README).", "HOAT DONG" if ok else "KHONG DUNG - can sua config")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="chi kiem tra API roi dung")
    ap.add_argument("--start", default=config.START_DATE)
    ap.add_argument("--end", default=config.END_DATE)
    args = ap.parse_args(argv)
    if args.probe:
        probe()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    s = session()
    windows = list(date_windows(args.start, args.end, config.PHISHSTATS_WINDOW_DAYS))
    total = 0
    for i, (ws, we) in enumerate(windows, 1):
        path = OUT / f"{ws.isoformat()}.jsonl"
        if path.exists():
            continue
        try:
            rows = collect_window(s, ws, we)
        except HttpError as e:
            log.error("Bo qua tuan %s do loi: %s", ws, e)
            continue
        n = write_jsonl(path, rows)
        total += n
        log.info("[%d/%d] %s..%s: %d URL", i, len(windows), ws, we - timedelta(days=1), n)
    log.info("Xong. Them %d URL trong lan chay nay.", total)


if __name__ == "__main__":
    main(sys.argv[1:])
