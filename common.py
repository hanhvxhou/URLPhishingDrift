"""Ham dung chung: HTTP co retry, xu ly quy, ghi/doc JSONL, logging."""
from __future__ import annotations

import json
import logging
import random
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Iterator

import requests

import config


# ------------------------------------------------------------------ logging
def get_logger(name: str) -> logging.Logger:
    config.LOGS.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.FileHandler(config.LOGS / f"{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


# ------------------------------------------------------------------ HTTP
def make_session(extra_headers: dict | None = None) -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = config.USER_AGENT
    if extra_headers:
        s.headers.update(extra_headers)
    return s


class HttpError(RuntimeError):
    def __init__(self, status: int, url: str, body: str = ""):
        super().__init__(f"HTTP {status} for {url}: {body[:300]}")
        self.status = status


def get_with_retry(session: requests.Session, url: str, params=None, logger=None,
                   ok_statuses=(200,), stream=False, retries=None) -> requests.Response:
    """GET co exponential backoff cho 429/5xx/loi mang. Tra ve response hop le
    hoac nem HttpError cho loi 4xx khong the thu lai."""
    delay = 2.0
    max_retries = retries or config.HTTP_MAX_RETRIES
    for attempt in range(1, max_retries + 1):
        try:
            r = session.get(url, params=params, timeout=config.HTTP_TIMEOUT, stream=stream)
        except requests.RequestException as e:
            if logger:
                logger.warning("Loi mang (%s), thu lai %d/%d sau %.0fs", e, attempt,
                               max_retries, delay)
            time.sleep(delay + random.random())
            delay = min(delay * 2, 300)
            continue
        if r.status_code in ok_statuses:
            return r
        if r.status_code == 429 or r.status_code >= 500:
            wait = delay
            ra = r.headers.get("Retry-After")
            if ra and ra.isdigit():
                wait = max(wait, int(ra))
            if logger:
                logger.warning("HTTP %d, thu lai %d/%d sau %.0fs", r.status_code, attempt,
                               max_retries, wait)
            time.sleep(wait + random.random())
            delay = min(delay * 2, 300)
            continue
        raise HttpError(r.status_code, r.url, r.text)
    raise HttpError(-1, url, "het so lan thu lai")


# ------------------------------------------------------------------ quy
def to_quarter(d: date | datetime) -> str:
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def quarter_bounds(q: str) -> tuple[date, date]:
    """'2020Q1' -> (2020-01-01, 2020-04-01) [start, end)."""
    y, n = int(q[:4]), int(q[5])
    start = date(y, 3 * (n - 1) + 1, 1)
    end = date(y + 1, 1, 1) if n == 4 else date(y, 3 * n + 1, 1)
    return start, end


def all_quarters(start: str = config.START_DATE, end: str = config.END_DATE) -> list[str]:
    s = date.fromisoformat(start)
    e = date.fromisoformat(end)
    out, cur = [], date(s.year, 3 * ((s.month - 1) // 3) + 1, 1)
    while cur < e:
        q = to_quarter(cur)
        out.append(q)
        cur = quarter_bounds(q)[1]
    return out


def date_windows(start: str, end: str, days: int) -> Iterator[tuple[date, date]]:
    cur, e = date.fromisoformat(start), date.fromisoformat(end)
    while cur < e:
        nxt = min(cur + timedelta(days=days), e)
        yield cur, nxt
        cur = nxt


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ JSONL
def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)  # ghi nguyen tu: file chi xuat hien khi da ghi xong
    return n


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
