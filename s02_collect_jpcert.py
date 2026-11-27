"""Buoc 2 - Tai danh sach URL phishing cua JPCERT/CC (GitHub: JPCERTCC/phishurl-list).

Uu tien `git clone` repo (can cai Git); neu khong co git thi doc tung file CSV qua GitHub API.
Moi file la mot thang (vd 2023/202311.csv), cot: date,URL,description.
Ket qua: data/raw/jpcert/jpcert_all.jsonl  (cot: url, date, description, file)
Luu y: kiem tra LICENSE cua repo truoc khi cong bo lai du lieu.
"""
from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
import sys
import time

import config
from common import get_logger, get_with_retry, make_session, write_jsonl

log = get_logger("s02_jpcert")
OUT = config.RAW / "jpcert"
API = "https://api.github.com/repos/{repo}/contents/{path}"


def session():
    headers = {"Accept": "application/vnd.github+json"}
    tok = os.environ.get(config.GITHUB_TOKEN_ENV)
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return make_session(headers)


def list_csv_files(s, path: str) -> list[dict]:
    """Liet ke de quy cac file .csv duoi 'path'."""
    r = get_with_retry(s, API.format(repo=config.JPCERT_REPO, path=path), logger=log,
                       ok_statuses=(200, 404))
    if r.status_code == 404:
        log.warning("Khong co thu muc %s", path)
        return []
    out = []
    for item in r.json():
        if item["type"] == "dir":
            out += list_csv_files(s, item["path"])
        elif item["name"].lower().endswith(".csv"):
            out.append(item)
    time.sleep(0.5)
    return out


def pick(row: dict, *names):
    low = {k.strip().lower(): v for k, v in row.items() if k}
    for n in names:
        if n in low and low[n]:
            return low[n].strip()
    return None


def parse_csv(text: str, fname: str) -> list[dict]:
    text = text.lstrip("﻿")
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        url = pick(row, "url")
        if not url:
            continue
        rows.append({"url": url, "date": pick(row, "date"),
                     "description": pick(row, "description", "brand"), "file": fname})
    return rows


def via_git() -> list[dict] | None:
    """Uu tien git clone (nhanh, khong ton gioi han API). Tra ve None neu khong co git."""
    if not shutil.which("git"):
        return None
    repo_dir = OUT / "repo"
    url = f"https://github.com/{config.JPCERT_REPO}"
    try:
        if (repo_dir / ".git").exists():
            subprocess.run(["git", "-C", str(repo_dir), "pull", "-q"], check=True)
        else:
            subprocess.run(["git", "clone", "-q", "--depth", "1", url, str(repo_dir)], check=True)
    except (subprocess.CalledProcessError, OSError) as e:
        log.warning("git clone that bai (%s) - chuyen sang GitHub API", e)
        return None
    rows, months = [], set()
    for y in config.JPCERT_YEARS:
        for f in sorted((repo_dir / str(y)).glob("*.csv")):
            part = parse_csv(f.read_text(encoding="utf-8"), f"{y}/{f.name}")
            log.info("%s/%s: %d URL", y, f.name, len(part))
            rows += part
            months.add(f.stem)
    check_months(months)
    return rows


def check_months(months: set[str]):
    """Canh bao thang bi thieu (vd file bi phan mem diet virus cach ly vi chua URL doc hai)."""
    import pandas as pd
    expected = {p.strftime("%Y%m") for p in pd.period_range(config.START_DATE, config.END_DATE,
                                                            freq="M")[:-1]}
    missing = sorted(expected - months)
    if missing:
        log.warning("THIEU %d file thang: %s. Kiem tra Windows Security > Protection history "
                    "(file chua URL phishing hay bi cach ly), them thu muc data vao Exclusions, "
                    "xoa data/raw/jpcert/repo roi chay lai.", len(missing), ", ".join(missing))
    else:
        log.info("Du %d file thang tu %s den %s.", len(expected), min(expected), max(expected))


def main():
    rows = via_git()
    if rows is not None:
        n = write_jsonl(OUT / "jpcert_all.jsonl", rows)
        log.info("Xong (git): %d URL -> %s", n, OUT / "jpcert_all.jsonl")
        return
    s = session()
    files = []
    for y in config.JPCERT_YEARS:
        files += list_csv_files(s, str(y))
    log.info("Tim thay %d file CSV", len(files))
    raw = make_session()  # tai raw khong tinh vao gioi han GitHub API
    allrows = []
    for f in sorted(files, key=lambda x: x["path"]):
        r = get_with_retry(raw, f["download_url"], logger=log)
        r.encoding = "utf-8"
        rows = parse_csv(r.text, f["path"])
        log.info("%s: %d URL", f["path"], len(rows))
        allrows += rows
        time.sleep(0.2)
    n = write_jsonl(OUT / "jpcert_all.jsonl", allrows)
    log.info("Xong: %d URL -> %s", n, OUT / "jpcert_all.jsonl")


if __name__ == "__main__":
    main()
    sys.exit(0)
