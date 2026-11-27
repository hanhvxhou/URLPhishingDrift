"""Buoc 5 - Chuan hoa URL, loai trung, gan quy, chia train / heldout (H_i) / locked.

Dau vao : data/raw/{phishstats,jpcert,commoncrawl}
Dau ra  : data/processed/main.csv.gz      (PhishStats + benign)   -> truc thoi gian chinh
          data/processed/jpcert.csv.gz    (JPCERT/CC + benign)    -> truc kiem chung doc lap
          data/processed/stats_<ten>.csv  (thong ke theo quy, dua vao bai bao)
          data/processed/phishstats_score.txt (phan phoi score de chon nguong)

Quy tac (khop voi Giao thuc thi nghiem):
  * Chuan hoa: host viet thuong, bo fragment, bo port mac dinh, giu path/query/userinfo,
    host luu ca dang Unicode (NFKC) lan Punycode; "refang" hxxp / [.] neu co.
  * eTLD+1 theo Public Suffix List CO phan private (tldextract).
  * Phishing: thoi diem = lan dau xuat hien; trung URL thi lay thoi diem som nhat.
  * Benign: bo URL trung voi phishing; bo theo BENIGN_FILTER (mac dinh: host da tung la phishing).
  * Tran MAX_PER_ETLD1_PER_QUARTER URL / eTLD+1 / quy / nhan.
  * Chia theo bam eTLD+1 (co salt): cung eTLD+1 luon cung nhom o MOI quy -> domain-disjoint.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pandas as pd
import tldextract

import config
from common import all_quarters, get_logger, read_jsonl, to_quarter

log = get_logger("s05_normalize")
BENIGN_FILTER = "host"   # "host" | "etld1" | "exact"  (xem README)

# Dung ban PSL dong goi san trong tldextract: khong can mang, co dinh phien ban de tai lap.
_EXTRACT = tldextract.TLDExtract(include_psl_private_domains=True, suffix_list_urls=())
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_HOST_OK = re.compile(r"^[a-z0-9_.\-\[\]:]+$")
_YYYYMM = re.compile(r"(\d{4})(\d{2})\.csv$")


# ------------------------------------------------------------------ chuan hoa URL
def refang(u: str) -> str:
    u = re.sub(r"^hxxp", "http", u, flags=re.I)
    return u.replace("[.]", ".").replace("(.)", ".").replace("[:]", ":").replace("[://]", "://")


def _host_unicode(host: str) -> str:
    labels = []
    for lab in host.split("."):
        if lab.startswith("xn--"):
            try:
                lab = lab.encode("ascii").decode("idna")
            except (UnicodeError, ValueError):
                pass
        labels.append(lab)
    return unicodedata.normalize("NFKC", ".".join(labels))


def _host_ascii(host_u: str) -> str:
    try:
        return host_u.encode("idna").decode("ascii")
    except (UnicodeError, ValueError):
        return host_u


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def normalize_url(raw) -> dict | None:
    if not isinstance(raw, str):
        return None
    u = refang(raw.strip().strip('"').strip("'"))
    if not u:
        return None
    u = u.replace(" ", "%20")  # dau cach trong path la URL phishing that, ma hoa thay vi bo
    if not _SCHEME_RE.match(u):
        u = "http://" + u
    try:
        p = urlsplit(u)
        port = p.port
    except ValueError:
        return None
    scheme = p.scheme.lower()
    if scheme not in ("http", "https") or not p.hostname:
        return None
    host_raw = p.hostname.rstrip(".").lower()
    host_u = _host_unicode(host_raw)
    host_a = _host_ascii(host_u)
    if not _HOST_OK.match(host_a):
        return None
    userinfo = p.netloc.rsplit("@", 1)[0] + "@" if "@" in p.netloc else ""
    if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{userinfo}{host_a}:{port}"
    else:
        netloc = f"{userinfo}{host_a}"
    path = p.path or "/"
    url_norm = urlunsplit((scheme, netloc, path, p.query, ""))
    ip = _is_ip(host_a)
    if ip:
        etld1, suffix = host_a, ""
    else:
        ext = _EXTRACT(host_u)
        suffix = ext.suffix
        etld1 = ".".join(x for x in (ext.domain, ext.suffix) if x) or host_u
        etld1 = _host_ascii(etld1)
    return {
        "url_norm": url_norm,
        "host_unicode": host_u,
        "host_ascii": host_a,
        "etld1": etld1,
        "tld": suffix,
        "is_ip": ip,
        "is_idn": "xn--" in host_a,
        "has_userinfo": bool(userinfo),
        "length": len(url_norm),
        "path_depth": len([s for s in path.split("/") if s]),
    }


# ------------------------------------------------------------------ nap du lieu tho
def _files(sub: str, pattern: str) -> list[Path]:
    return sorted((config.RAW / sub).glob(pattern))


def load_phishstats() -> pd.DataFrame:
    rows = [r for f in _files("phishstats", "*.jsonl") for r in read_jsonl(f)]
    df = pd.DataFrame(rows, columns=["id", "url", "date", "score"])
    df["first_seen"] = pd.to_datetime(df["date"], utc=True, errors="coerce", format="mixed")
    df["source"], df["label"] = "phishstats", 1
    return df[["url", "first_seen", "score", "source", "label"]]


def load_jpcert() -> pd.DataFrame:
    rows = [r for f in _files("jpcert", "*.jsonl") for r in read_jsonl(f)]
    df = pd.DataFrame(rows, columns=["url", "date", "description", "file"])
    # Gio JPCERT/CC khong kem mui gio; gia dinh la gio Nhat (JST) roi doi sang UTC.
    t = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    if t.dt.tz is None:
        t = t.dt.tz_localize("Asia/Tokyo", ambiguous="NaT", nonexistent="NaT")
    t = t.dt.tz_convert("UTC")
    # Dong thieu ngay: lay ngay 1 cua thang theo ten file (vd 2023/202311.csv)
    miss = t.isna()
    if miss.any():
        ym = df.loc[miss, "file"].astype(str).str.extract(_YYYYMM)
        fb = pd.to_datetime(ym[0] + "-" + ym[1] + "-01", errors="coerce", utc=True)
        t.loc[miss] = fb
        log.info("  JPCERT: %d dong thieu ngay, lay theo ten file thang", int(miss.sum()))
    df["first_seen"] = t
    df["score"], df["source"], df["label"] = None, "jpcert", 1
    return df[["url", "first_seen", "score", "source", "label"]]


def load_benign() -> pd.DataFrame:
    frames = []
    for sub, src in (("commoncrawl", "commoncrawl"), ("tranco_roots", "tranco_root")):
        rows = [r for f in _files(sub, "*Q?.jsonl") for r in read_jsonl(f)]
        df = pd.DataFrame(rows, columns=["url", "timestamp", "quarter", "crawl"])
        df["source"] = src
        frames.append(df)
        log.info("  benign %s: %d URL", src, len(df))
    df = pd.concat(frames, ignore_index=True)
    df["first_seen"] = pd.to_datetime(df["timestamp"], format="%Y%m%d%H%M%S", utc=True,
                                      errors="coerce")
    df["score"], df["label"] = None, 0
    return df[["url", "first_seen", "quarter", "score", "source", "label"]]


# ------------------------------------------------------------------ xu ly
def add_norm(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    norm = df["url"].map(normalize_url)
    keep = norm.notna()
    df = df[keep].copy()
    df = pd.concat([df.reset_index(drop=True),
                    pd.DataFrame(list(norm[keep])).reset_index(drop=True)], axis=1)
    df = df[df["length"] >= config.MIN_URL_LEN]
    log.info("  chuan hoa: %d -> %d URL hop le", n0, len(df))
    return df


def assign_time(df: pd.DataFrame) -> pd.DataFrame:
    start = pd.Timestamp(config.START_DATE, tz="UTC")
    end = pd.Timestamp(config.END_DATE, tz="UTC")
    if "quarter" not in df or df["quarter"].isna().all():
        df = df[df["first_seen"].notna()
                & (df["first_seen"] >= start) & (df["first_seen"] < end)].copy()
        df["quarter"] = df["first_seen"].map(to_quarter)
    return df


def dedup_phish(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    key = df["url_norm"].str.replace(r"^https?://", "", regex=True)  # http/https cung URL = trung
    df = df.assign(_k=key).sort_values("first_seen").drop_duplicates("_k", keep="first")
    df = df.drop(columns="_k")
    log.info("  loai trung phishing (ke ca chi khac http/https): %d -> %d", n0, len(df))
    return df


def filter_benign(benign: pd.DataFrame, phish_all: pd.DataFrame) -> pd.DataFrame:
    n0 = len(benign)
    benign = benign.drop_duplicates("url_norm")
    log.info("  loai trung benign: %d -> %d", n0, len(benign))
    n0 = len(benign)
    bad = benign["url_norm"].isin(set(phish_all["url_norm"]))
    if BENIGN_FILTER == "host":
        bad |= benign["host_ascii"].isin(set(phish_all["host_ascii"]))
    elif BENIGN_FILTER == "etld1":
        bad |= benign["etld1"].isin(set(phish_all["etld1"]))
    benign = benign[~bad]
    log.info("  loc benign (%s): %d -> %d", BENIGN_FILTER, n0, len(benign))
    return benign


def cap_per_etld1(df: pd.DataFrame, k: int) -> pd.DataFrame:
    n0 = len(df)
    df = (df.sample(frac=1.0, random_state=config.RANDOM_SEED)
            .groupby(["quarter", "label", "etld1"], group_keys=False).head(k))
    log.info("  tran %d URL/eTLD+1/quy: %d -> %d", k, n0, len(df))
    return df


def split_bucket(etld1: str) -> int:
    h = hashlib.sha1(f"{config.SPLIT_SALT}|{etld1}".encode("utf-8")).hexdigest()
    return int(h[:8], 16) % 100


def assign_split(df: pd.DataFrame) -> pd.DataFrame:
    """Chia theo nhom eTLD+1 (bam co salt, co dinh o MOI quy):
         bucket < HELDOUT                 -> heldout (H_i)   : domain chua tung vao train/val
         HELDOUT <= bucket < HELDOUT+VAL  -> val             : chon nguong / early stopping
         con lai                          -> train
       Quy khoa: locked_heldout (domain chua tung thay - danh gia CHINH, TD-strict)
                 locked_seen    (domain thuoc nhom train/val - chi de doi chieu, TD-natural)"""
    b = df["etld1"].map(split_bucket)
    held = b < config.HELDOUT_PERCENT
    val = (b >= config.HELDOUT_PERCENT) & (b < config.HELDOUT_PERCENT + config.VAL_PERCENT)
    locked = df["quarter"].isin(config.LOCKED_QUARTERS)
    df["split"] = "train"
    df.loc[val, "split"] = "val"
    df.loc[held, "split"] = "heldout"
    df.loc[locked & held, "split"] = "locked_heldout"
    df.loc[locked & ~held, "split"] = "locked_seen"
    return df


_HEX = re.compile(r"[0-9a-f]{8,}")
_DIG = re.compile(r"\d+")
_RND = re.compile(r"(?<=[./-])[a-z]{12,}(?=[./-])")


def url_skeleton(url_norm: str) -> str:
    """Khuon URL: bo scheme, thay chuoi hex dai, so, nhan chu dai ngau nhien bang ky hieu.
    Dung de phat hien URL cung chien dich nhung khac domain (near-duplicate)."""
    u = re.sub(r"^https?://", "", url_norm.lower())
    return _RND.sub("<R>", _DIG.sub("<D>", _HEX.sub("<H>", u)))


def flag_near_dup(df: pd.DataFrame) -> pd.DataFrame:
    """near_dup_train = True neu khuon URL (cung nhan) da xuat hien trong TRAIN o quy <= quy
    cua dong do. Dung de bao cao ket qua tren tap con 'strict' (loai near-duplicate)."""
    df["skeleton"] = df["url_norm"].map(url_skeleton)
    tr = df[df["split"] == "train"]
    first_q = tr.groupby(["label", "skeleton"])["quarter"].min().to_dict()
    key = list(zip(df["label"], df["skeleton"]))
    fq = pd.Series([first_q.get(k, "9999Q9") for k in key], index=df.index)
    df["near_dup_train"] = (df["split"] != "train") & (fq <= df["quarter"])
    return df


def path_template(url_norm: str) -> str:
    """Khuon path cua chien dich: bo host, thay hex/so/nhan dai; giu ten tham so query."""
    rest = re.sub(r"^https?://[^/]+", "", url_norm.lower()) or "/"
    path, _, query = rest.partition("?")
    keys = "&".join(sorted(k.split("=")[0] for k in query.split("&") if k)) if query else ""
    t = _RND.sub("<R>", _DIG.sub("<D>", _HEX.sub("<H>", path)))
    return t + ("?" + keys if keys else "")


def cap_campaign(phish: pd.DataFrame, k: int) -> pd.DataFrame:
    """Toi da k URL phishing / khuon path / quy (khong ap cho URL chi co domain '/')."""
    n0 = len(phish)
    phish = phish.assign(_t=phish["url_norm"].map(path_template))
    root = phish["_t"].eq("/")
    capped = (phish[~root].sample(frac=1.0, random_state=config.RANDOM_SEED)
              .groupby(["quarter", "_t"], group_keys=False).head(k))
    phish = pd.concat([phish[root], capped]).drop(columns="_t")
    log.info("  tran %d URL/khuon chien dich/quy: %d -> %d", k, n0, len(phish))
    return phish


def cap_tld_share(benign: pd.DataFrame, max_share: float, exempt: list[str]) -> pd.DataFrame:
    """Moi quy, moi duoi ten mien (tru 'exempt', vd .com) chiem toi da max_share so benign.
    Ly do: file Parquet o vi tri phan vi co dinh doi khi roi dung vung .gov/.edu cua bang SURT
    -> mot quy co hang nghin URL .gov, quy sau khong co: drift gia va shortcut 'duoi => benign'."""
    n0 = len(benign)
    parts = []
    for q, g in benign.groupby("quarter"):
        cap = max(1, int(max_share * len(g)))
        g = g.sample(frac=1.0, random_state=config.RANDOM_SEED)
        tld = g["tld"].fillna("").replace("", "(ip)")
        keep = tld.isin(exempt) | (tld.groupby(tld).cumcount() < cap)
        parts.append(g[keep])
    out = pd.concat(parts) if parts else benign
    log.info("  tran %.0f%% benign/duoi ten mien/quy (tru %s): %d -> %d",
             100 * max_share, ",".join(exempt), n0, len(out))
    return out


def _is_root(df: pd.DataFrame) -> pd.Series:
    return (df["path_depth"] == 0) & ~df["url_norm"].str.contains("?", regex=False)


def match_structure(benign: pd.DataFrame, phish: pd.DataFrame) -> pd.DataFrame:
    """Moi quy: lay mau benign sao cho ti le URL chi-co-domain va phan phoi do dai cua URL
    co path GIONG phishing cua quy do (loai sai lech do cach thu thap: benign Common Crawl la
    trang sau, phishing feed chu yeu la trang chu). Tong benign = min(so phishing, kha nang dap ung); bin thieu thi lay
    het, khong bu bang bin khac (giu phan phoi khop). In khoang cach TV truoc/sau."""
    out, report = [], []
    for q, pq in phish.groupby("quarter"):
        bq = benign[benign["quarter"] == q]
        if bq.empty:
            continue
        # Nhom: 'R-w'/'R-n' = URL chi co domain, co/khong 'www.' (KHONG chia theo do dai: do dai luc do = do dai ten
        # mien, la tin hieu that); 'N-k' = URL co path, chia theo nhom do dai cua phishing.
        npq = pq[~_is_root(pq)]
        edges = sorted(set(npq["length"].quantile([.2, .4, .6, .8]).round().tolist())) \
            if len(npq) else []

        def bins(x):
            lb = pd.cut(x["length"], [-1] + edges + [10**6], labels=False).astype(str)
            w = x["host_ascii"].astype(str).str.startswith("www.")
            # trang chu: khop ca ti le 'www.' (vi 'www.' cua benign trang chu do ta gan)
            return pd.Series([("R-w" if ww else "R-n") if r else f"N-{l}"
                              for r, ww, l in zip(_is_root(x), w, lb)], index=x.index)
        pbin, bbin = bins(pq), bins(bq)
        share = pbin.value_counts(normalize=True)
        avail = bbin.value_counts()
        n_target = min(len(pq), len(bq))
        # he so lon nhat de khong bin nao vuot qua so benign co san
        main_bins = [b for b in share.index if share[b] >= 0.05 and avail.get(b, 0) > 0]
        scale = min([1.0] + [avail[b] / (share[b] * n_target) for b in main_bins]
                    ) if config.MATCH_STRICT else 1.0
        picked = []
        for b, sh in share.items():
            want = int(round(sh * n_target * scale))
            pool = bq[bbin == b]
            picked.append(pool.sample(min(want, len(pool)), random_state=config.RANDOM_SEED))
        sel = pd.concat(picked)
        tv_before = 0.5 * share.sub(bbin.value_counts(normalize=True), fill_value=0).abs().sum()
        sbin = bbin.loc[sel.index].value_counts(normalize=True)
        tv_after = 0.5 * share.sub(sbin, fill_value=0).abs().sum()
        report.append((q, len(pq), len(bq), len(sel), round(tv_before, 3), round(tv_after, 3)))
        out.append(sel)
    rep = pd.DataFrame(report, columns=["quarter", "n_phish", "benign_pool", "benign_chon",
                                        "TV_truoc", "TV_sau"])
    log.info("  khop cau truc benign/phishing:\n%s", rep.to_string(index=False))
    return pd.concat(out) if out else benign.iloc[0:0]


def quarter_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (q, lab), g in df.groupby(["quarter", "label"]):
        top = g["tld"].replace("", "(ip)").value_counts().head(5)
        rows.append({
            "quarter": q, "label": "phishing" if lab == 1 else "benign",
            "n_url": len(g), "n_etld1": g["etld1"].nunique(),
            "pct_idn": round(100 * g["is_idn"].mean(), 2),
            "pct_ip": round(100 * g["is_ip"].mean(), 2),
            "median_len": int(g["length"].median()),
            "median_depth": float(g["path_depth"].median()),
            "top_tld": ", ".join(f"{t}:{c}" for t, c in top.items()),
            "n_train": int((g["split"] == "train").sum()),
            "n_val": int((g["split"] == "val").sum()),
            "n_heldout": int((g["split"] == "heldout").sum()),
            "n_locked_heldout": int((g["split"] == "locked_heldout").sum()),
            "n_locked_seen": int((g["split"] == "locked_seen").sum()),
            "pct_neardup_eval": round(100 * g.loc[g["split"] != "train", "near_dup_train"].mean(), 1)
            if (g["split"] != "train").any() else 0.0,
        })
    return pd.DataFrame(rows).sort_values(["quarter", "label"])


COLUMNS = ["url", "url_norm", "label", "source", "first_seen", "quarter", "split", "near_dup_train",
           "skeleton", "etld1",
           "host_unicode", "host_ascii", "tld", "is_ip", "is_idn", "has_userinfo",
           "length", "path_depth", "score"]


def build(name: str, phish: pd.DataFrame, benign: pd.DataFrame) -> pd.DataFrame:
    log.info("[%s] gop %d phishing + %d benign", name, len(phish), len(benign))
    phish = cap_per_etld1(cap_campaign(phish, config.MAX_PER_TEMPLATE_PER_QUARTER),
                          config.MAX_PER_ETLD1_PER_QUARTER)
    if config.MATCH_STRUCTURE:
        # khop tren TOAN BO kho benign (nhieu URL/domain) roi moi ap tran URL/eTLD+1
        benign = match_structure(benign, phish)
    benign = cap_per_etld1(benign, config.MAX_PER_ETLD1_PER_QUARTER)
    benign = cap_tld_share(benign, config.BENIGN_MAX_TLD_SHARE, config.BENIGN_TLD_EXEMPT)
    df = pd.concat([phish, benign], ignore_index=True)
    df = assign_split(df)
    df = flag_near_dup(df)
    df = df.sort_values(["quarter", "label", "first_seen"])[COLUMNS]
    out = config.PROCESSED / f"{name}.csv.gz"
    df.to_csv(out, index=False, compression="gzip")
    st = quarter_stats(df)
    st.to_csv(config.PROCESSED / f"stats_{name}.csv", index=False)
    log.info("[%s] -> %s (%d dong)\n%s", name, out, len(df),
             st[["quarter", "label", "n_url", "n_etld1", "n_train", "n_val", "n_heldout",
                 "n_locked_heldout", "pct_neardup_eval"]]
             .to_string(index=False))
    small = st[st["n_url"] < 5000]
    if len(small):
        log.warning("[%s] %d (quy, nhan) duoi 5.000 URL - can nhac gop theo nua nam:\n%s",
                    name, len(small), small[["quarter", "label", "n_url"]].to_string(index=False))
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-score", type=float, default=config.PHISHSTATS_MIN_SCORE,
                    help="nguong score PhishStats (mac dinh lay tu config)")
    args = ap.parse_args(argv)
    config.PROCESSED.mkdir(parents=True, exist_ok=True)

    log.info("Nap PhishStats ...")
    ps = load_phishstats()
    if len(ps):
        desc = pd.to_numeric(ps["score"], errors="coerce").describe(
            percentiles=[.05, .1, .25, .5, .75, .9])
        (config.PROCESSED / "phishstats_score.txt").write_text(desc.to_string(), encoding="utf-8")
        log.info("Phan phoi score PhishStats:\n%s", desc.to_string())
        if args.min_score is not None:
            n0 = len(ps)
            ps = ps[pd.to_numeric(ps["score"], errors="coerce") >= args.min_score]
            log.info("  loc score >= %s: %d -> %d", args.min_score, n0, len(ps))
    ps = dedup_phish(assign_time(add_norm(ps))) if len(ps) else ps

    log.info("Nap JPCERT/CC ...")
    jp = load_jpcert()
    jp = dedup_phish(assign_time(add_norm(jp))) if len(jp) else jp

    log.info("Nap benign (Common Crawl) ...")
    bn = load_benign()
    if not len(bn):
        sys.exit("Chua co du lieu benign - chay s03 va s04 truoc.")
    bn = add_norm(bn)
    bn = bn[bn["quarter"].isin(set(all_quarters()))]
    phish_all = pd.concat([x for x in (ps, jp) if len(x)], ignore_index=True)
    bn = filter_benign(bn, phish_all)

    if len(ps):
        build("main", ps, bn)
    else:
        log.warning("Khong co du lieu PhishStats - bo qua main.csv.gz")
    if len(jp):
        build("jpcert", jp, bn)
    else:
        log.warning("Khong co du lieu JPCERT/CC - bo qua jpcert.csv.gz")


if __name__ == "__main__":
    main(sys.argv[1:])
