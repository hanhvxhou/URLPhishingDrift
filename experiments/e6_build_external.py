"""E6a - Tap kiem chung NGUON THU HAI: phishing OpenPhish (feed cong khai), 2024Q4-2026Q3.

  python experiments\\e6_build_external.py                       (tu clone github.com/openphish/public_feed)
  python experiments\\e6_build_external.py --firstseen data\\raw\\openphish\\openphish_firstseen.tsv.gz

Nguon: lich su git cua feed OpenPhish (bat dau 10/2024); thoi diem = lan dau URL xuat hien trong feed
(gio commit, UTC). Chi dung de DANH GIA, khong bao gio de train.
Xu ly giong buoc 5 de so sanh duoc voi JPCERT/CC:
  * chuan hoa URL, eTLD+1 theo PSL co phan private (ham normalize_url cua s05)
  * domain-disjoint: CHI giu eTLD+1 thuoc nhom heldout cua phep bam co salt (bucket < HELDOUT_PERCENT)
    va KHONG xuat hien trong bat ky URL train/val nao cua JPCERT -> mo hinh chua tung thay domain nay
  * bo URL trung URL JPCERT, bo host co trong benign (tranh xung dot nhan)
  * tran 20 URL / eTLD+1 / quy va 50 URL / khuon chien dich / quy; lay toi da --max-per-quarter / quy
Benign cua moi quy = benign heldout (hoac locked_heldout) cua jpcert.csv.gz -> chi doi nguon phishing.

Dau ra (canh file du lieu):
  ext_openphish.csv.gz       : phishing OpenPhish (label 1), cot giong pool E3 + task = quy
  adv_ext_openphish.csv.gz   : tap doi khang transfer/rand (500 seed / quy), surrogate lexical train tren
                               JPCERT train <= quy (quy khoa: <= 2026Q1), tu khoa tu phishing JPCERT truoc quy
  ext_openphish_stats.csv
"""
from __future__ import annotations

import argparse
import gzip
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):          # console Windows (cp1252) khong in duoc Δ, ±
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import e3_attacks as A                 # noqa: E402
import exp_config as C                 # noqa: E402
import exp_data as D                   # noqa: E402
from e3_gen_adv import COLS, Surrogate  # noqa: E402

QUARTERS = ["2024Q4", "2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1", "2026Q2", "2026Q3"]
FEED = "https://github.com/openphish/public_feed"


def extract_firstseen(repo: Path, out: Path):
    """Doc lich su feed.txt: moi dong '+' moi la URL them vao; giu lan xuat hien dau tien."""
    if not (repo / ".git").exists():
        print(f"clone {FEED} -> {repo}")
        subprocess.run(["git", "clone", "-q", FEED, str(repo)], check=True)
    else:
        subprocess.run(["git", "-C", str(repo), "pull", "-q"], check=False)
    p = subprocess.Popen(["git", "-C", str(repo), "log", "--reverse", "--format=@@C %aI", "-p",
                          "--unified=0", "--", "feed.txt"], stdout=subprocess.PIPE, text=True,
                         encoding="utf-8", errors="replace")
    seen, d = set(), None
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for line in p.stdout:
            if line.startswith("@@C "):
                d = line[4:].strip()
            elif line.startswith("+") and not line.startswith("+++"):
                u = line[1:].strip()
                if u and u not in seen:
                    seen.add(u)
                    f.write(f"{d}\t{u}\n")
    p.wait()
    print(f"  {len(seen):,} URL khac nhau -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.DATA_FILE))
    ap.add_argument("--firstseen", default=None, help="file tsv.gz (thoi diem<TAB>url) da trich san")
    ap.add_argument("--repo", default=str(HERE.parent / "data" / "raw" / "openphish" / "public_feed"))
    ap.add_argument("--max-per-quarter", type=int, default=4000)
    ap.add_argument("--seeds-per-quarter", type=int, default=500)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--surrogate-max", type=int, default=100000)
    ap.add_argument("--rng", type=int, default=2028)
    ap.add_argument("--quarters", nargs="+", default=QUARTERS, help=argparse.SUPPRESS)  # de test
    a = ap.parse_args()
    import config                                       # noqa: E402  (config cua pipeline du lieu)
    from s05_normalize_split import (cap_campaign, cap_per_etld1, normalize_url,  # noqa: E402
                                     split_bucket)

    data = Path(a.data)
    fs = Path(a.firstseen) if a.firstseen else data.parent.parent / "raw" / "openphish" / "openphish_firstseen.tsv.gz"
    if not fs.exists():
        extract_firstseen(Path(a.repo), fs)
    raw = pd.read_csv(fs, sep="\t", names=["t", "url"], quoting=3, dtype=str)
    raw["first_seen"] = pd.to_datetime(raw["t"], utc=True, errors="coerce")
    raw = raw.dropna(subset=["first_seen"])
    raw["quarter"] = raw["first_seen"].dt.year.astype(str) + "Q" + ((raw["first_seen"].dt.month - 1) // 3 + 1).astype(str)
    raw = raw[raw["quarter"].isin(a.quarters)]
    print(f"OpenPhish tho trong {a.quarters[0]}..{a.quarters[-1]}: {len(raw):,}")

    t0 = time.time()
    norm = raw["url"].map(normalize_url)
    keep = norm.notna()
    ph = pd.concat([raw[keep].reset_index(drop=True)[["first_seen", "quarter"]],
                    pd.DataFrame(list(norm[keep]))], axis=1)
    ph = ph[ph["length"] >= config.MIN_URL_LEN]
    ph = ph.sort_values("first_seen").drop_duplicates("url_norm", keep="first")
    print(f"  chuan hoa + bo trung: {len(ph):,} ({time.time() - t0:.0f}s)")

    jp = D.load(data)
    seen_dom = set(jp.loc[jp["split"].isin(["train", "val"]), "etld1"])
    jp_urls = set(jp["url_norm"])
    benign_hosts = set(jp.loc[jp["label"] == 0, "host_ascii"])
    n0 = len(ph)
    ph = ph[ph["etld1"].map(split_bucket) < config.HELDOUT_PERCENT]
    n1 = len(ph)
    ph = ph[~ph["etld1"].isin(seen_dom) & ~ph["url_norm"].isin(jp_urls) & ~ph["host_ascii"].isin(benign_hosts)]
    print(f"  domain-disjoint: nhom heldout {n0:,} -> {n1:,}; bo domain/URL/host da thay -> {len(ph):,}")
    ph["label"] = 1
    ph = cap_per_etld1(cap_campaign(ph, config.MAX_PER_TEMPLATE_PER_QUARTER), config.MAX_PER_ETLD1_PER_QUARTER)
    ph = (ph.sample(frac=1.0, random_state=a.rng).groupby("quarter", group_keys=False)
            .head(a.max_per_quarter).sort_values(["quarter", "first_seen"]))
    ph["task"] = ph["quarter"]
    ph["source"] = "openphish"
    ph = ph.reset_index(drop=True)
    ph["row_id"] = np.arange(len(ph))
    outp = data.parent / "ext_openphish.csv.gz"
    ph[["row_id", "task", "quarter", "label", "source"] + COLS].to_csv(outp, index=False, compression="gzip")
    stats = ph.groupby("quarter").agg(n=("url_norm", "size"), etld1=("etld1", "nunique"),
                                      bare_host=("path_depth", lambda s: float((s == 0).mean())),
                                      length=("length", "median")).reset_index()
    print(stats.to_string(index=False))
    stats.to_csv(data.parent / "ext_openphish_stats.csv", index=False)
    print(f"-> {outp}")

    # ---------------- tap doi khang cho nguon ngoai (ke tan cong chi biet du lieu JPCERT train <= quy)
    rng = np.random.default_rng(a.rng)
    tr = jp[(jp["split"] == "train")]
    dev_q = sorted(q for q in tr["quarter"].unique() if q not in C.LOCKED)
    out_rows, sur_cache = [], {}
    for q in a.quarters:
        g = ph[ph["quarter"] == q]
        if g.empty:
            continue
        lim = min(q, dev_q[-1])                       # quy khoa: attacker biet toi 2026Q1
        known = tr[tr["quarter"] <= lim]
        kws = A.keywords_from(tr.loc[(tr["quarter"] < q) & (tr["label"] == 1), "etld1"])
        if lim not in sur_cache:
            sur_cache = {lim: Surrogate(a.rng).fit(known.sample(min(a.surrogate_max, len(known)),
                                                                random_state=0))}
        sur = sur_cache[lim]
        seeds = g.sample(min(a.seeds_per_quarter, len(g)), random_state=int(rng.integers(1 << 31)))
        cand = []
        for rid, url in zip(seeds["row_id"], seeds["url_norm"]):
            for plan, d, chain, rec in A.candidates_for_seed(url, rng, kws, a.k):
                rec.update(task=q, seed_row_id=rid, family=plan, depth=d, chain=chain, label=1)
                cand.append(rec)
        cd = pd.DataFrame(cand)
        cd["sur_score"] = sur.score(cd)
        cd["order"] = np.arange(len(cd))
        grp = cd.groupby(["seed_row_id", "family"], sort=False)
        out_rows += [cd.loc[grp["order"].idxmin()].assign(kind="rand"),
                     cd.loc[grp["sur_score"].idxmin()].assign(kind="transfer")]
        print(f"  {q}: {len(seeds)} seed, {len(cd):,} ung vien | surrogate goc {sur.score(seeds).mean():.3f} "
              f"-> transfer {out_rows[-1]['sur_score'].mean():.3f}", flush=True)
    adv = pd.concat(out_rows, ignore_index=True)
    adv = adv[["task", "seed_row_id", "kind", "family", "depth", "chain", "label", "sur_score"] + COLS]
    advp = data.parent / "adv_ext_openphish.csv.gz"
    adv.to_csv(advp, index=False, compression="gzip")
    print(f"-> {advp} ({len(adv):,} URL)")


if __name__ == "__main__":
    main()
