"""Buoc 4 - Lay URL benign day du (co path) tu Common Crawl cho moi quy.

Moi quy: chon dot crawl gan giua quy nhat; duyet tap domain on dinh (buoc 3) theo thu tu
ngau nhien co dinh, lay du CC_DOMAINS_PER_QUARTER domain CO du lieu (domain loi/khong co
capture duoc bu bang domain tiep theo). Moi domain doc 1 trang index ngau nhien, chon toi da
CC_URLS_PER_DOMAIN URL (uu tien URL co path).

Index server cua Common Crawl gioi han toc do: giu CC_SLEEP >= 1 giay. Script ghi tien do
theo domain nen co the dung va chay lai.
Ket qua: data/raw/commoncrawl/<quy>.jsonl
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from datetime import date, datetime
from urllib.parse import urlsplit

import config
from common import (HttpError, all_quarters, get_logger, get_with_retry, make_session,
                    quarter_bounds, read_jsonl)

log = get_logger("s04_commoncrawl")
OUT = config.RAW / "commoncrawl"
CRAWL_RE = re.compile(r"CC-MAIN-(\d{4})-(\d{2})$")


def crawl_date(crawl_id: str) -> date | None:
    m = CRAWL_RE.match(crawl_id)
    if not m:
        return None
    y, w = int(m.group(1)), int(m.group(2))
    try:
        return date.fromisocalendar(y, w, 1)
    except ValueError:
        return None


def choose_crawls(collinfo: list[dict]) -> dict[str, dict]:
    crawls = [(crawl_date(c["id"]), c) for c in collinfo]
    crawls = [(d, c) for d, c in crawls if d]
    chosen = {}
    for q in all_quarters():
        s, e = quarter_bounds(q)
        mid = s + (e - s) / 2
        d, c = min(crawls, key=lambda dc: abs((dc[0] - mid).days))
        chosen[q] = c
        flag = "" if s <= d < e else "  (NGOAI QUY - khong co dot crawl trong quy nay)"
        log.info("%s -> %s (%s)%s", q, c["id"], d, flag)
    return chosen


def is_root(url: str) -> bool:
    p = urlsplit(url)
    return p.path in ("", "/") and not p.query


def pick_urls(captures: list[dict], k: int, rng: random.Random) -> list[dict]:
    uniq = {}
    for c in captures:
        uniq.setdefault(c["url"], c)
    caps = list(uniq.values())
    rng.shuffle(caps)
    nonroot = [c for c in caps if not is_root(c["url"])]
    root = [c for c in caps if is_root(c["url"])]
    n_nonroot = min(len(nonroot), round(k * config.CC_NONROOT_RATIO))
    picked = nonroot[:n_nonroot]
    picked += root[: k - len(picked)]
    if len(picked) < k:
        picked += nonroot[n_nonroot: n_nonroot + (k - len(picked))]
    return picked


def _base_params(domain: str) -> list[tuple[str, str]]:
    return [("url", domain), ("matchType", "domain"), ("output", "json"),
            ("fl", "url,timestamp,status,mime"), ("filter", "status:200"),
            ("filter", "mime:text/html")]


def query_domain(s, cdx_api: str, domain: str, rng: random.Random) -> list[dict]:
    """Truy van theo TRANG (moi trang = 1 khoi index ~3.000 dong) thay vi quet ca domain:
    nhe cho may chu, tranh loi 504 voi domain lon. Chon trang ngau nhien de khong thien
    ve phan dau bang chu cai cua index (SURT)."""
    r = get_with_retry(s, cdx_api, params=_base_params(domain) + [("showNumPages", "true"),
                       ("pageSize", "1")], logger=log, ok_statuses=(200, 404),
                       retries=config.CC_RETRIES)
    if r.status_code == 404:
        return []
    try:
        info = json.loads(r.text.strip().splitlines()[0])
        pages = int(info["pages"]) if isinstance(info, dict) else int(info)
    except (ValueError, KeyError, IndexError, TypeError):
        pages = 1
    if pages <= 0:
        return []
    time.sleep(config.CC_SLEEP)
    page = rng.randrange(pages)
    r = get_with_retry(s, cdx_api, params=_base_params(domain) + [
        ("page", str(page)), ("pageSize", "1"), ("limit", str(config.CC_CDX_LIMIT))],
        logger=log, ok_statuses=(200, 404), retries=config.CC_RETRIES)
    if r.status_code == 404:          # "No Captures found"
        return []
    out = []
    for line in r.text.splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def main():
    stable_path = config.RAW / "tranco" / "stable_domains.txt"
    if not stable_path.exists():
        sys.exit("Chua co stable_domains.txt - chay s03_collect_tranco.py truoc.")
    stable = sorted(stable_path.read_text(encoding="utf-8").split())
    OUT.mkdir(parents=True, exist_ok=True)
    s = make_session()
    collinfo = get_with_retry(s, config.CC_COLLINFO, logger=log).json()
    crawls = choose_crawls(collinfo)

    for q, crawl in crawls.items():
        out_path = OUT / f"{q}.jsonl"
        done_path = OUT / f"{q}.done_domains.txt"
        if out_path.exists() and not done_path.exists():
            continue  # quy da hoan tat
        rng = random.Random(f"{config.RANDOM_SEED}-{q}")
        order = stable[:]
        rng.shuffle(order)   # thu tu co dinh theo quy; domain loi se duoc bu bang domain ke tiep
        part_path = OUT / f"{q}.partial.jsonl"
        done = set(done_path.read_text().split()) if done_path.exists() else set()
        ok = {r["domain"] for r in read_jsonl(part_path)} if part_path.exists() else set()
        target = min(config.CC_DOMAINS_PER_QUARTER, len(order))
        fails = 0
        with part_path.open("a", encoding="utf-8") as part, done_path.open("a") as dlog:
            for dom in order:
                if len(ok) >= target:
                    break
                if dom in done:
                    continue
                drng = random.Random(f"{config.RANDOM_SEED}-{q}-{dom}")  # tai lap duoc khi chay lai
                try:
                    caps = query_domain(s, crawl["cdx-api"], dom, drng)
                    fails = 0
                except HttpError as e:
                    fails += 1
                    log.warning("%s %s: bo qua (%s)", q, dom, str(e)[:120])
                    if fails >= config.CC_MAX_CONSECUTIVE_FAILS:
                        sys.exit(f"{fails} domain loi lien tiep: may chu Common Crawl index dang qua "
                                 "tai. Tien do da luu - chay lai sau 30-60 phut.")
                    continue  # khong danh dau 'done' -> lan chay sau thu lai domain nay
                picked = pick_urls(caps, config.CC_URLS_PER_DOMAIN, drng)
                for c in picked:
                    part.write(json.dumps({"url": c["url"], "timestamp": c["timestamp"],
                                           "domain": dom, "crawl": crawl["id"],
                                           "quarter": q}) + "\n")
                if picked:
                    ok.add(dom)
                dlog.write(dom + "\n")
                dlog.flush()
                part.flush()
                done.add(dom)
                if len(done) % 50 == 0:
                    log.info("%s: %d/%d domain co du lieu (da thu %d)", q, len(ok), target, len(done))
                time.sleep(config.CC_SLEEP)
        rows = list(read_jsonl(part_path)) if part_path.exists() else []
        part_path.replace(out_path)
        done_path.unlink(missing_ok=True)
        log.info("%s xong: %d URL benign tu %s", q, len(rows), crawl["id"])


if __name__ == "__main__":
    main()
    sys.exit(0)
