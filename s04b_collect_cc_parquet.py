"""Buoc 4 (PHUONG AN B) - Lay URL benign tu bang chi muc Parquet cua Common Crawl bang DuckDB.

Dung khi may chu index.commoncrawl.org qua tai (loi 504 lien tuc o s04_collect_commoncrawl.py).
Khong goi may chu index: doc truc tiep file Parquet cong khai tren data.commoncrawl.org
(CloudFront), chi tai cac cot can thiet.

Cach lay mau (moi quy, dung dot crawl giong s04):
  * Danh muc file: crawl-data/<crawl>/cc-index-table.paths.gz, chi lay subset=warc.
  * Bang duoc sap xep theo SURT (TLD dao nguoc), nen moi file la mot "lat cat" lien tuc cua
    khong gian domain. Lay CCP_FILES_PER_CRAWL file o cac VI TRI PHAN VI CO DINH (vd 20/40/60/80%)
    => ti le TLD giua cac quy giong nhau, khong tao drift gia.
  * Giu URL status 200, MIME text/html, thuoc tap domain on dinh (buoc 3); moi domain toi da
    CCP_URLS_PER_DOMAIN URL (uu tien URL co path), toi da CCP_MAX_DOMAINS_PER_QUARTER domain.

Ket qua: data/raw/commoncrawl/<quy>.jsonl  (cung dinh dang s04 -> s05 dung duoc ngay)
Dung luong tai: moi file chi tai cac cot can thiet (khoang vai tram MB); ~27 quy x 4 file.
"""
from __future__ import annotations

import gzip
import io
import json
import random
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd

import config
from common import HttpError, get_logger, get_with_retry, make_session, read_jsonl, write_jsonl
from s04_collect_commoncrawl import choose_crawls, pick_urls

log = get_logger("s04b_cc_parquet")
OUT = config.RAW / "commoncrawl"
CACHE = config.RAW / "commoncrawl" / "_parquet_parts"   # ket qua tung file, de chay lai


def list_parquet(s, crawl_id: str) -> list[str]:
    """Danh sach duong dan tuong doi cua file Parquet subset=warc, da sap xep."""
    rel = f"crawl-data/{crawl_id}/cc-index-table.paths.gz"
    base = config.CCP_DATA_BASE
    if base.startswith("http"):
        r = get_with_retry(s, base + rel, logger=log)
        raw = r.content
    else:
        raw = (Path(base) / rel).read_bytes()
    lines = gzip.GzipFile(fileobj=io.BytesIO(raw)).read().decode().split()
    parts = sorted(p for p in lines if "/subset=warc/" in p and p.endswith(".parquet"))
    if not parts:
        raise RuntimeError(f"Khong tim thay file subset=warc trong {rel}")
    return parts


def pick_files(parts: list[str], k: int) -> list[str]:
    """k file o cac phan vi deu nhau (1/(k+1), 2/(k+1), ...): co dinh giua cac quy."""
    n = len(parts)
    idx = sorted({round(q * (n - 1) / (k + 1)) for q in range(1, k + 1)})
    return [parts[i] for i in idx]


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    if config.CCP_DATA_BASE.startswith("http"):
        con.execute("INSTALL httpfs; LOAD httpfs;")
        con.execute("SET http_retries=8; SET http_retry_wait_ms=2000; SET http_timeout=120000;")
    con.execute("SET enable_progress_bar=false;")
    return con


def read_part(con, url: str, stable: list[str]) -> pd.DataFrame:
    con.register("stable_df", pd.DataFrame({"domain": stable}))
    q = f"""
        SELECT p.url, p.url_host_registered_domain AS domain,
               strftime(p.fetch_time, '%Y%m%d%H%M%S') AS timestamp
        FROM read_parquet('{url}') p
        JOIN stable_df s ON p.url_host_registered_domain = s.domain
        WHERE p.fetch_status = 200 AND p.content_mime_detected = 'text/html'
    """
    return con.execute(q).df()


def collect_quarter(con, s, q: str, crawl: dict, stable: list[str]) -> list[dict]:
    parts = pick_files(list_parquet(s, crawl["id"]), config.CCP_FILES_PER_CRAWL)
    frames = []
    for rel in parts:
        cache = CACHE / q / (Path(rel).name + ".csv.gz")
        if cache.exists():
            frames.append(pd.read_csv(cache, dtype=str))
            continue
        url = config.CCP_DATA_BASE.rstrip("/") + "/" + rel
        t0 = time.time()
        for attempt in range(1, 4):
            try:
                df = read_part(con, url, stable)
                break
            except duckdb.Error as e:
                log.warning("%s %s: loi doc (%s), thu lai %d/3", q, Path(rel).name, str(e)[:150], attempt)
                time.sleep(30 * attempt)
        else:
            log.error("%s: bo qua file %s", q, rel)
            continue
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False, compression="gzip")
        log.info("%s %s: %d URL thuoc tap domain on dinh (%.0f giay)", q, Path(rel).name,
                 len(df), time.time() - t0)
        frames.append(df)
    if not frames:
        return []
    allp = pd.concat(frames, ignore_index=True).drop_duplicates("url")
    rng = random.Random(f"{config.RANDOM_SEED}-{q}")
    domains = sorted(allp["domain"].unique())
    rng.shuffle(domains)
    domains = domains[: config.CCP_MAX_DOMAINS_PER_QUARTER]
    groups = {d: g for d, g in allp.groupby("domain")}
    rows = []
    for dom in domains:
        caps = groups[dom].to_dict("records")
        drng = random.Random(f"{config.RANDOM_SEED}-{q}-{dom}")
        for c in pick_urls(caps, config.CCP_URLS_PER_DOMAIN, drng):
            rows.append({"url": c["url"], "timestamp": c["timestamp"], "domain": dom,
                         "crawl": crawl["id"], "quarter": q})
    return rows


def main():
    stable_path = config.RAW / "tranco" / "stable_domains.txt"
    if not stable_path.exists():
        sys.exit("Chua co stable_domains.txt - chay s03_collect_tranco.py truoc.")
    stable = sorted(stable_path.read_text(encoding="utf-8").split())
    OUT.mkdir(parents=True, exist_ok=True)
    s = make_session()
    try:
        collinfo = get_with_retry(s, config.CC_COLLINFO, logger=log).json()
    except HttpError:
        sys.exit("Khong tai duoc collinfo.json tu index.commoncrawl.org - thu lai sau.")
    crawls = choose_crawls(collinfo)
    con = connect()
    for q, crawl in crawls.items():
        out_path = OUT / f"{q}.jsonl"
        if out_path.exists():
            log.info("%s: da co, bo qua", q)
            continue
        rows = collect_quarter(con, s, q, crawl, stable)
        n = write_jsonl(out_path, rows)
        nd = len({r["domain"] for r in rows})
        log.info("%s xong: %d URL benign tu %d domain (%s)", q, n, nd, crawl["id"])
        if n < 5000:
            log.warning("%s: duoi 5.000 URL - tang CCP_FILES_PER_CRAWL trong config.py, xoa %s "
                        "roi chay lai (file da tai duoc giu trong cache)", q, out_path.name)


if __name__ == "__main__":
    main()
    sys.exit(0)
