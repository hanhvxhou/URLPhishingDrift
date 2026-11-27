"""Kiem tra offline (khong can mang): chuan hoa URL, chia quy, chon crawl, va chay
toan bo buoc 5 tren du lieu gia lap. Chay: python test_offline.py"""
import json
import random
import shutil
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

import config


def check(cond, msg):
    assert cond, msg
    print("  ok -", msg)


def test_units():
    from common import all_quarters, quarter_bounds, to_quarter
    from s04_collect_commoncrawl import crawl_date, pick_urls
    from s05_normalize_split import normalize_url, split_bucket

    print("Don vi:")
    qs = all_quarters()
    check(qs[0] == "2020Q1" and qs[-1] == "2026Q3" and len(qs) == 27, "27 quy Q1/2020..Q3/2026")
    check(quarter_bounds("2020Q4") == (date(2020, 10, 1), date(2021, 1, 1)), "bien quy Q4")
    check(to_quarter(date(2023, 6, 30)) == "2023Q2", "to_quarter")
    check(crawl_date("CC-MAIN-2020-05") == date(2020, 1, 27), "ngay dot crawl tu id")

    n = normalize_url("HTTPS://WWW.Example.COM:443/Login?a=1#frag")
    check(n["url_norm"] == "https://www.example.com/Login?a=1", "bo port mac dinh, fragment, ha host")
    check(n["etld1"] == "example.com", "eTLD+1")
    n = normalize_url("hxxp://evil[.]example[.]co.uk/x")
    check(n and n["etld1"] == "example.co.uk", "refang + PSL nhieu cap")
    n = normalize_url("http://xn--exmple-cua.com/")
    check(n["is_idn"] and n["host_unicode"] == "exämple.com", "IDN: giu ca Unicode va Punycode")
    n = normalize_url("http://paypal.com@evil.top/a")
    check(n["has_userinfo"] and n["etld1"] == "evil.top", "userinfo khong lua eTLD+1")
    n = normalize_url("myname.github.io/login")
    check(n["etld1"] == "myname.github.io", "PSL private: github.io tach rieng")
    n = normalize_url("http://192.168.1.10:8080/p")
    check(n["is_ip"] and n["url_norm"] == "http://192.168.1.10:8080/p", "host IP, giu port la")
    check(normalize_url("ftp://x.com") is None and normalize_url(None) is None, "bo URL khong hop le")
    check(split_bucket("a.com") == split_bucket("a.com"), "chia co dinh theo eTLD+1")

    caps = [{"url": f"https://a.com/p{i}"} for i in range(20)] + [{"url": "https://a.com/"}]
    picked = pick_urls(caps, 8, random.Random(1))
    roots = sum(p["url"] == "https://a.com/" for p in picked)
    check(len(picked) == 8 and roots <= 1, "chon URL uu tien co path")


def test_matching():
    print("Khop cau truc va tran chien dich:")
    import s05_normalize_split as s5
    check(s5.path_template("https://a.com/?code=diqggm") == s5.path_template("http://b.net/?code=zzz9"),
          "khuon chien dich bo host, giu ten tham so")
    check(s5.path_template("https://a.com/") == "/", "trang chu co khuon '/'")
    rows = [{"url_norm": f"https://d{i}.top/?code=x{i}", "quarter": "2025Q4", "label": 1} for i in range(120)]
    rows += [{"url_norm": f"https://r{i}.top/", "quarter": "2025Q4", "label": 1} for i in range(80)]
    ph = pd.DataFrame(rows)
    out = s5.cap_campaign(ph, 50)
    check((out.url_norm.str.contains("code")).sum() == 50 and (~out.url_norm.str.contains("code")).sum() == 80,
          "tran 50 URL/khuon, khong tran trang chu")
    rng = random.Random(3)
    def mk(n, root_share, lab, www):
        r = []
        for i in range(n):
            root = rng.random() < root_share
            host = ("www." if rng.random() < www else "") + f"s{lab}{i}.com"
            path = "/" if root else "/" + "a" * rng.randrange(5, 60)
            u = "https://" + host + path
            r.append({"url_norm": u, "host_ascii": host, "length": len(u), "quarter": "2022Q1",
                      "path_depth": 0 if root else 1, "label": lab})
        return pd.DataFrame(r)
    phish, ben = mk(1000, 0.75, 1, 0.2), mk(5000, 0.3, 0, 0.5)
    sel = s5.match_structure(ben, phish)
    root_share = (sel.path_depth == 0).mean()
    www_root = sel[sel.path_depth == 0].host_ascii.str.startswith("www.").mean()
    check(abs(root_share - 0.75) < 0.05, f"ti le trang chu benign khop phishing (0.75 -> {root_share:.2f})")
    check(abs(www_root - 0.2) < 0.06, f"ti le www cua trang chu khop phishing (0.2 -> {www_root:.2f})")


def test_tld_cap():
    print("Tran duoi ten mien benign:")
    import s05_normalize_split as s5
    rows = [{"quarter": "2025Q4", "tld": "gov", "url": f"g{i}"} for i in range(1500)]
    rows += [{"quarter": "2025Q4", "tld": "com", "url": f"c{i}"} for i in range(1500)]
    rows += [{"quarter": "2025Q4", "tld": "de", "url": f"d{i}"} for i in range(100)]
    out = s5.cap_tld_share(pd.DataFrame(rows), 0.10, ["com"])
    vc = out["tld"].value_counts()
    check(vc["gov"] == 310 and vc["com"] == 1500 and vc["de"] == 100,
          "gov 1500 -> 310 (10% cua 3100), com khong tran, de giu nguyen")


def test_pipeline():
    print("Pipeline buoc 5 tren du lieu gia lap:")
    tmp = Path(tempfile.mkdtemp())
    config.RAW, config.PROCESSED, config.LOGS = tmp / "raw", tmp / "processed", tmp / "logs"
    rng = random.Random(0)
    (config.RAW / "phishstats").mkdir(parents=True)
    (config.RAW / "jpcert").mkdir(parents=True)
    (config.RAW / "commoncrawl").mkdir(parents=True)

    ps = []
    for i in range(3000):
        d = pd.Timestamp("2020-01-01") + pd.Timedelta(days=rng.randrange(0, 2465))
        dom = f"evil{rng.randrange(400)}.top"
        ps.append({"id": i, "url": f"http://{dom}/login/{rng.randrange(50)}",
                   "date": d.strftime("%Y-%m-%dT%H:%M:%S.000Z"), "score": rng.random() * 10})
    ps.append({"id": 9999, "url": "http://shared-host.com/phish", "date": "2021-03-01", "score": 9})
    ps.append({"id": 10000, "url": "http://old.top/x", "date": "2019-12-31", "score": 9})
    (config.RAW / "phishstats" / "2020-01-01.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ps))

    jp = [{"url": f"https://jp{rng.randrange(100)}.xyz/a", "date": f"202{rng.randrange(0, 6)}/0{rng.randrange(1, 9)}/15",
           "description": "Brand", "file": "x.csv"} for _ in range(500)]
    (config.RAW / "jpcert" / "jpcert_all.jsonl").write_text("\n".join(json.dumps(r) for r in jp))

    from common import all_quarters, quarter_bounds
    for q in all_quarters():
        s, _ = quarter_bounds(q)
        rows = [{"url": f"https://www.good{rng.randrange(300)}.com/page/{rng.randrange(40)}",
                 "timestamp": s.strftime("%Y%m%d") + "120000", "domain": "x", "crawl": "c",
                 "quarter": q} for _ in range(200)]
        rows.append({"url": "http://shared-host.com/about", "timestamp": s.strftime("%Y%m%d") + "120000",
                     "domain": "shared-host.com", "crawl": "c", "quarter": q})
        (config.RAW / "commoncrawl" / f"{q}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    import s05_normalize_split as s5
    s5.main([])
    main = pd.read_csv(config.PROCESSED / "main.csv.gz")
    jpc = pd.read_csv(config.PROCESSED / "jpcert.csv.gz")
    check(main["quarter"].min() == "2020Q1" and "2019Q4" not in set(main["quarter"]), "bo URL truoc 2020")
    check(not ((main.label == 0) & (main.host_ascii == "shared-host.com")).any(),
          "benign cung host voi phishing bi loai")
    check(main.groupby(["quarter", "label", "etld1"]).size().max() <= config.MAX_PER_ETLD1_PER_QUARTER,
          "tran URL/eTLD+1/quy")
    grp = main["split"].map({"train": "seen", "val": "val", "locked_seen": "seen",
                             "heldout": "eval", "locked_heldout": "eval"})
    check(grp.notna().all(), "chi co cac nhom train/val/heldout/locked_heldout/locked_seen")
    is_eval = main["split"].isin(["heldout", "locked_heldout"])
    check(is_eval.groupby(main["etld1"]).nunique().max() == 1,
          "moi eTLD+1 hoac luon thuoc tap danh gia, hoac khong bao gio (moi quy)")
    nl = main[~main.quarter.isin(config.LOCKED_QUARTERS) & ~is_eval]
    check(nl.groupby("etld1")["split"].nunique().max() == 1, "train va val tach domain")
    check(set(main.loc[main.quarter.isin(config.LOCKED_QUARTERS), "split"]) <= {"locked_heldout", "locked_seen"},
          "quy khoa chi gom locked_heldout / locked_seen")
    check(set(main.loc[~main.quarter.isin(config.LOCKED_QUARTERS), "split"]) <= {"train", "val", "heldout"},
          "quy khong khoa khong co nhom locked")
    check((~main.loc[main.split == "train", "near_dup_train"]).all(), "co near_dup_train chi danh dau tap danh gia")
    nonlk = ~main.quarter.isin(config.LOCKED_QUARTERS)
    frac = (main[nonlk].split == "heldout").mean()
    check(0.05 < frac < 0.4, f"ti le heldout ~{config.HELDOUT_PERCENT}% (thuc te {frac:.0%})")
    check(len(jpc) > 0 and (jpc.source.isin(["jpcert", "commoncrawl"])).all(), "tao jpcert.csv.gz")
    check((config.PROCESSED / "stats_main.csv").exists(), "co bang thong ke theo quy")
    import s06_audit_leakage as s6
    check(s6.audit("main") and s6.audit("jpcert"), "s06: khong co leakage cung (L1-L6 PASS)")
    # Co tinh tao leakage: dua 1 domain heldout vao train -> audit phai bat duoc
    bad = main.copy()
    dom = bad.loc[bad.split == "heldout", "etld1"].iloc[0]
    bad.loc[bad.index[(bad.etld1 == dom)][:1], "split"] = "train"
    bad.to_csv(config.PROCESSED / "leaky.csv.gz", index=False, compression="gzip")
    check(not s6.audit("leaky"), "s06 phat hien leakage khi co tinh tron domain heldout vao train")
    shutil.rmtree(tmp, ignore_errors=True)  # Windows: file log con mo


class _Resp:
    def __init__(self, status, text):
        self.status_code, self.text, self.headers, self.url = status, text, {}, "fake"

    def json(self):
        return json.loads(self.text)


class _FakeCC:
    """Gia lap index server: bad.com luon 504, empty.com khong co capture, con lai 3 trang."""
    def __init__(self):
        self.headers, self.calls = {}, []

    def get(self, url, params=None, timeout=None, stream=False):
        p = dict(params)
        self.calls.append(p)
        dom = p["url"]
        if dom.startswith("bad"):
            return _Resp(504, "gateway timeout")
        if dom.startswith("empty"):
            return _Resp(404, "No Captures found")
        if "showNumPages" in p:
            return _Resp(200, json.dumps({"pages": 3, "pageSize": 1, "blocks": 3}))
        lines = [json.dumps({"url": f"https://{dom}/p{p['page']}-{i}", "timestamp": "20200302000000",
                             "status": "200", "mime": "text/html"}) for i in range(30)]
        return _Resp(200, "\n".join(lines))


def test_commoncrawl_mock():
    print("Common Crawl (may chu gia lap):")
    import s04_collect_commoncrawl as s4
    tmp = Path(tempfile.mkdtemp())
    config.RAW, config.LOGS = tmp / "raw", tmp / "logs"
    s4.OUT = config.RAW / "commoncrawl"
    (config.RAW / "tranco").mkdir(parents=True)
    doms = [f"good{i}.com" for i in range(30)] + ["bad1.com", "bad2.com"] + ["empty1.com"]
    (config.RAW / "tranco" / "stable_domains.txt").write_text("\n".join(doms))
    fake = _FakeCC()
    s4.make_session = lambda: fake
    old = (config.CC_SLEEP, config.CC_DOMAINS_PER_QUARTER, config.CC_RETRIES)
    config.CC_SLEEP, config.CC_DOMAINS_PER_QUARTER, config.CC_RETRIES = 0, 10, 1
    s4.get_with_retry.__globals__["time"].sleep = lambda *_: None
    s4.choose_crawls = lambda _: {"2020Q1": {"id": "CC-MAIN-2020-10", "cdx-api": "x"}}
    s4.get_with_retry_orig = s4.get_with_retry
    real = s4.get_with_retry
    s4.get_with_retry = lambda s, url, **kw: (_Resp(200, "[]") if url == config.CC_COLLINFO
                                              else real(s, url, **kw))
    s4.main()
    rows = [json.loads(x) for x in (s4.OUT / "2020Q1.jsonl").read_text().splitlines()]
    got = {r["domain"] for r in rows}
    check(len(got) == 10 and all(d.startswith("good") for d in got),
          "du 10 domain co du lieu; domain loi/rong duoc bu bang domain khac")
    check(all(len([r for r in rows if r["domain"] == d]) <= config.CC_URLS_PER_DOMAIN for d in got),
          "toi da CC_URLS_PER_DOMAIN URL/domain")
    check(any("page" in c for c in fake.calls) and all("limit" not in c or "page" in c for c in fake.calls),
          "truy van theo trang (page/pageSize), khong quet ca domain")
    check(not (s4.OUT / "2020Q1.done_domains.txt").exists(), "don file tien do khi xong quy")
    config.CC_SLEEP, config.CC_DOMAINS_PER_QUARTER, config.CC_RETRIES = old
    shutil.rmtree(tmp, ignore_errors=True)  # Windows: file log con mo


def test_cc_parquet_local():
    """Phuong an B tren 'Common Crawl gia' cuc bo: 10 file Parquet cung schema that."""
    print("Common Crawl Parquet (du lieu gia lap cuc bo):")
    try:
        import duckdb
    except ImportError:
        print("  (bo qua: chua cai duckdb - pip install duckdb)")
        return
    import gzip as gz
    import s04b_collect_cc_parquet as s4b
    tmp = Path(tempfile.mkdtemp())
    config.RAW, config.LOGS = tmp / "raw", tmp / "logs"
    s4b.OUT, s4b.CACHE = config.RAW / "commoncrawl", config.RAW / "commoncrawl" / "_parquet_parts"
    base = tmp / "cc"
    crawl = "CC-MAIN-2020-10"
    pdir = base / "cc-index/table/cc-main/warc" / f"crawl={crawl}" / "subset=warc"
    pdir.mkdir(parents=True)
    stable = [f"site{i:03d}.com" for i in range(200)]
    con = duckdb.connect()
    rels = []
    for k in range(10):   # 10 file, moi file 1 lat domain lien tuc (giong sap xep SURT)
        doms = stable[k * 20:(k + 1) * 20] + [f"other{k}-{j}.net" for j in range(5)]
        rows = []
        for d in doms:
            for j in range(40):
                rows.append((f"https://www.{d}/path/{j}" if j else f"https://www.{d}/", d,
                             200 if j % 10 else 404, "text/html" if j % 7 else "application/pdf"))
        df = pd.DataFrame(rows, columns=["url", "url_host_registered_domain", "fetch_status",
                                         "content_mime_detected"])
        df["fetch_status"] = df["fetch_status"].astype("int16")
        df["fetch_time"] = pd.Timestamp("2020-03-02 10:00:00")
        name = f"part-{k:05d}-x.c000.gz.parquet"
        con.register("t", df)
        con.execute(f"COPY t TO '{(pdir / name).as_posix()}' (FORMAT PARQUET)")
        con.unregister("t")
        rels.append(f"cc-index/table/cc-main/warc/crawl={crawl}/subset=warc/{name}")
    rels.append(f"cc-index/table/cc-main/warc/crawl={crawl}/subset=robotstxt/part-00000.parquet")
    mdir = base / "crawl-data" / crawl
    mdir.mkdir(parents=True)
    (mdir / "cc-index-table.paths.gz").write_bytes(gz.compress("\n".join(rels).encode()))
    old = (config.CCP_DATA_BASE, config.CCP_FILES_PER_CRAWL, config.CCP_URLS_PER_DOMAIN)
    config.CCP_DATA_BASE, config.CCP_FILES_PER_CRAWL, config.CCP_URLS_PER_DOMAIN = str(base), 4, 20

    check(s4b.pick_files([f"p{i}" for i in range(300)], 4) == ["p60", "p120", "p179", "p239"],
          "chon file o phan vi co dinh 20/40/60/80%")
    rows = s4b.collect_quarter(s4b.connect(), None, "2020Q1", {"id": crawl}, stable)
    df = pd.DataFrame(rows)
    check(len(df) > 0 and df["domain"].isin(stable).all(), "chi giu domain trong tap on dinh")
    check(df.groupby("domain").size().max() <= 20, "toi da 20 URL/domain")
    check(df["domain"].nunique() == 80, "4 file x 20 domain on dinh = 80 domain")
    bad = {f"https://www.{d}/path/{j}" for d in stable for j in range(40) if j % 10 == 0 or j % 7 == 0}
    check(not df["url"].isin(bad).any(), "loai status khac 200 va MIME khac text/html")
    check((df["timestamp"] == "20200302100000").all(), "timestamp dung dinh dang s05")
    rows2 = s4b.collect_quarter(s4b.connect(), None, "2020Q1", {"id": crawl}, stable)
    check(rows2 == rows, "chay lai cho ket qua giong het (cache + seed co dinh)")
    config.CCP_DATA_BASE, config.CCP_FILES_PER_CRAWL, config.CCP_URLS_PER_DOMAIN = old
    shutil.rmtree(tmp, ignore_errors=True)  # Windows: file log con mo


if __name__ == "__main__":
    test_units()
    test_commoncrawl_mock()
    test_cc_parquet_local()
    test_matching()
    test_tld_cap()
    test_pipeline()
    print("TAT CA KIEM TRA DEU DAT")
