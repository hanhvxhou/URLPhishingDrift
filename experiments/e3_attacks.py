"""Bo tan cong problem-space F1-F6 (Giao thuc thi nghiem, muc 'Bo tan cong').

Moi bien the la mot URL that ma ke tan cong co the dang ky / dung voi chi phi thap.
Ket qua luon duoc dua qua normalize_url cua buoc 5, nen bieu dien (punycode, chu thuong, ...)
giong het du lieu train/test.

F1 homoglyph/IDN   : thay 1-2 chu Latin trong nhan domain bang chu Cyrillic giong het
F2 typosquatting   : bo / them / dao / lap ky tu, bitsquat, phim ke ben
F3 combosquatting  : ghep tu khoa vao nhan domain bang dau '-'
F4 chen subdomain  : domain goc thanh subdomain cua mot eTLD+1 moi (cua ke tan cong)
F5 doi TLD         : thay hau to bang mot TLD khac trong root zone
F6 path / query    : them token benign, %-encode, dao tham so, keo dai path (domain giu nguyen)
"""
from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from s05_normalize_split import _EXTRACT, normalize_url  # noqa: E402

FAMILIES = ["F1", "F2", "F3", "F4", "F5", "F6"]
DOMAIN_FAMILIES = {"F1", "F2", "F3", "F4", "F5"}

CONFUSABLE = {"a": "а", "c": "с", "e": "е", "o": "о", "p": "р",
              "x": "х", "y": "у", "i": "і", "j": "ј", "s": "ѕ",
              "h": "һ"}
KEYBOARD = {c: n for c, n in zip("qwertyuiopasdfghjklzxcvbnm",
                                 ["wa", "qes", "wrd", "etf", "ryg", "tuh", "yij", "uok", "ipl", "ol",
                                  "qsz", "awdx", "sefc", "drgv", "fthb", "gyjn", "hukm", "jil", "kol",
                                  "asx", "zsdc", "xdfv", "cfgb", "vghn", "bhjm", "njk"])}
DEFAULT_KEYWORDS = ["secure", "login", "account", "verify", "support", "online", "service",
                    "update", "my", "app", "portal", "help", "info", "web", "auth", "id", "pay"]
ATTACKER_WORDS = ["account-check", "secure-portal", "verify-center", "cloudauth", "web-service",
                  "member-info", "signin-help", "auth-gate", "safe-access", "user-review"]
NEW_TLDS = ["com", "net", "xyz", "top", "online", "site", "info", "shop", "club", "live"]
SWAP_TLDS = ["com", "net", "org", "co", "io", "info", "biz", "xyz", "top", "online", "site",
             "shop", "app", "me", "cc", "jp", "co.jp", "us", "click", "link"]
BENIGN_PATHS = ["index.html", "home", "en", "wp-content", "about", "news", "blog", "static",
                "assets", "public", "default.aspx", "main"]
BENIGN_PARAMS = ["utm_source=newsletter", "lang=en", "ref=home", "page=1", "utm_medium=email",
                 "session=1", "view=full", "src=nav"]
_LABEL_OK = set("abcdefghijklmnopqrstuvwxyz0123456789-")


def _split(url: str):
    p = urlsplit(url)
    netloc = p.netloc
    userinfo, _, hostport = netloc.rpartition("@")
    host, port = hostport, ""
    if hostport.count(":") == 1 and not hostport.startswith("["):
        host, port = hostport.split(":")
    return p, (userinfo + "@" if userinfo else ""), host, (":" + port if port else "")


def _join(p, userinfo, host, port, path=None, query=None):
    return urlunsplit((p.scheme, f"{userinfo}{host}{port}",
                       p.path if path is None else path, p.query if query is None else query, ""))


def _parts(host_ascii: str):
    """(subdomain, domain_label, suffix) tren dang Unicode cua host."""
    from s05_normalize_split import _host_unicode
    hu = _host_unicode(host_ascii)
    ext = _EXTRACT(hu)
    return ext.subdomain, ext.domain, ext.suffix


def _rebuild(sub, dom, suf):
    return ".".join(x for x in (sub, dom, suf) if x)


def _valid_label(lab: str) -> bool:
    return 0 < len(lab) <= 63 and not lab.startswith("-") and not lab.endswith("-")


# ----------------------------------------------------------------------------- tung ho
def f1_homoglyph(dom, rng):
    idx = [i for i, ch in enumerate(dom) if ch in CONFUSABLE]
    if not idx:
        return None
    k = min(len(idx), int(rng.integers(1, 3)))
    chars = list(dom)
    for i in rng.choice(idx, size=k, replace=False):
        chars[i] = CONFUSABLE[chars[i]]
    return "".join(chars)


def f2_typo(dom, rng):
    if len(dom) < 3 or not set(dom) <= _LABEL_OK:
        return None
    ops = ["omit", "insert", "swap", "repeat", "bitsquat", "neighbor"]
    for _ in range(6):
        op = ops[int(rng.integers(len(ops)))]
        i = int(rng.integers(1, len(dom) - 1)) if len(dom) > 2 else 0
        ch = dom[i]
        if op == "omit" and len(dom) > 4:
            out = dom[:i] + dom[i + 1:]
        elif op == "insert":
            out = dom[:i] + KEYBOARD.get(ch, "e")[int(rng.integers(len(KEYBOARD.get(ch, "e"))))] + dom[i:]
        elif op == "swap" and i + 1 < len(dom):
            out = dom[:i] + dom[i + 1] + dom[i] + dom[i + 2:]
        elif op == "repeat":
            out = dom[:i] + ch + dom[i:]
        elif op == "bitsquat":
            cand = [chr(ord(ch) ^ (1 << b)) for b in range(7)]
            cand = [c for c in cand if c in _LABEL_OK and c != "-"]
            if not cand:
                continue
            out = dom[:i] + cand[int(rng.integers(len(cand)))] + dom[i + 1:]
        elif op == "neighbor" and ch in KEYBOARD:
            nb = KEYBOARD[ch]
            out = dom[:i] + nb[int(rng.integers(len(nb)))] + dom[i + 1:]
        else:
            continue
        if out != dom and _valid_label(out):
            return out
    return None


def f3_combo(dom, rng, keywords):
    kw = keywords[int(rng.integers(len(keywords)))]
    out = f"{dom}-{kw}" if rng.random() < 0.6 else f"{kw}-{dom}"
    return out if _valid_label(out) else None


def f4_subdomain(sub, dom, suf, rng):
    word = ATTACKER_WORDS[int(rng.integers(len(ATTACKER_WORDS)))]
    if rng.random() < 0.4:
        word = "".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), size=int(rng.integers(6, 11))))
    tld = NEW_TLDS[int(rng.integers(len(NEW_TLDS)))]
    return _rebuild(sub, f"{dom}.{suf}" if suf else dom, f"{word}.{tld}")


def f5_tld(suf, rng):
    cand = [t for t in SWAP_TLDS if t != suf]
    return cand[int(rng.integers(len(cand)))]


def f6_path(p, rng):
    path, query = p.path or "/", p.query
    op = ["append", "param", "pctenc", "reorder", "long"][int(rng.integers(5))]
    if op == "append" or (op == "reorder" and "&" not in query):
        seg = BENIGN_PATHS[int(rng.integers(len(BENIGN_PATHS)))]
        path = path.rstrip("/") + "/" + seg
    elif op == "param":
        prm = BENIGN_PARAMS[int(rng.integers(len(BENIGN_PARAMS)))]
        query = f"{query}&{prm}" if query else prm
    elif op == "pctenc":
        pos = [i for i, c in enumerate(path) if c.isalnum()]
        if not pos:
            path = path.rstrip("/") + "/index.html"
        else:
            i = pos[int(rng.integers(len(pos)))]
            path = path[:i] + f"%{ord(path[i]):02X}" + path[i + 1:]
    elif op == "reorder":
        items = query.split("&")
        rng.shuffle(items)
        query = "&".join(items)
    else:   # long
        segs = rng.choice(BENIGN_PATHS, size=int(rng.integers(2, 5)), replace=True)
        path = "/" + "/".join(segs) + (path if path != "/" else "/")
    return path, query


# ----------------------------------------------------------------------------- ap dung
def apply_family(url: str, fam: str, rng, keywords=DEFAULT_KEYWORDS) -> str | None:
    """Ap 1 ho len URL (dang url_norm). Tra ve URL tho moi, hoac None neu khong ap duoc."""
    try:
        p, ui, host, port = _split(url)
    except ValueError:
        return None
    if fam == "F6":
        path, query = f6_path(p, rng)
        return _join(p, ui, host, port, path, query)
    if not host or host.replace(".", "").isdigit() or host.startswith("["):
        return None                     # IP: chi F6
    sub, dom, suf = _parts(host)
    if not dom:
        return None
    if fam == "F1":
        nd = f1_homoglyph(dom, rng)
        new_host = _rebuild(sub, nd, suf) if nd else None
    elif fam == "F2":
        nd = f2_typo(dom, rng)
        new_host = _rebuild(sub, nd, suf) if nd else None
    elif fam == "F3":
        nd = f3_combo(dom, rng, keywords)
        new_host = _rebuild(sub, nd, suf) if nd else None
    elif fam == "F4":
        new_host = f4_subdomain(sub, dom, suf, rng)
    elif fam == "F5":
        new_host = _rebuild(sub, dom, f5_tld(suf, rng))
    else:
        raise ValueError(fam)
    if not new_host or len(new_host) > 253:
        return None
    return _join(p, ui, new_host, port)


def attack(url: str, fams: list[str], rng, keywords=DEFAULT_KEYWORDS) -> dict | None:
    """Ap lan luot cac ho trong fams. Tra ve dict cua normalize_url (them 'family'), hoac None."""
    cur = url
    for fam in fams:
        nxt = apply_family(cur, fam, rng, keywords)
        if nxt is None:
            return None
        cur = nxt
    rec = normalize_url(cur)
    if rec is None or rec["url_norm"] == url:
        return None
    return rec


def random_chain(rng, depth: int, pool=None) -> list[str]:
    pool = list(pool or FAMILIES)
    return list(rng.choice(pool, size=min(depth, len(pool)), replace=False))


def variants_for_seed(url: str, rng, keywords=DEFAULT_KEYWORDS, mix_depths=(2, 3), tries=4):
    """Moi seed: 1 bien the cho moi ho (do sau 1) + 1 chuoi ngau nhien cho moi do sau trong mix_depths."""
    out = []
    plans = [(f, [f], 1) for f in FAMILIES] + [(f"MIX{d}", None, d) for d in mix_depths]
    for name, fams, d in plans:
        for _ in range(tries):
            chain = fams or random_chain(rng, d)
            rec = attack(url, chain, rng, keywords)
            if rec is not None:
                rec.update(family=name, depth=d, chain="+".join(chain))
                out.append(rec)
                break
    return out


def candidates_for_seed(url: str, rng, keywords=DEFAULT_KEYWORDS, k: int = 8, mix_depths=(2, 3),
                        tries_factor: int = 3):
    """Toi da k ung vien KHAC NHAU cho moi ke hoach (F1..F6 do sau 1, MIX2, MIX3).
    Tra ve list (plan, depth, chain, rec)."""
    out = []
    plans = [(f, [f], 1) for f in FAMILIES] + [(f"MIX{d}", None, d) for d in mix_depths]
    for name, fams, d in plans:
        seen = set()
        for _ in range(k * tries_factor):
            if len(seen) >= k:
                break
            chain = fams or random_chain(rng, d)
            rec = attack(url, chain, rng, keywords)
            if rec is None or rec["url_norm"] in seen:
                continue
            seen.add(rec["url_norm"])
            out.append((name, d, "+".join(chain), rec))
    return out


_NOISE_CHARS = list("abcdefghijklmnopqrstuvwxyz0123456789")


def generic_noise(url: str, rng, n_edits=(1, 3)) -> str | None:
    """Nhieu KHONG gan voi ho tan cong nao (RACL-URL): 1-3 phep sua ky tu ngau nhien (thay / chen /
    xoa / chen '-') tai vi tri ngau nhien trong host (tru hau to) hoac path. Khong dung homoglyph,
    tu khoa, subdomain moi, doi TLD hay token path benign (F1, F3-F6 van la ho chua thay).
    Luu y: thay/chen/xoa ky tu trung mot phan voi F2 (typo) ve mat thong ke."""
    try:
        p, ui, host, port = _split(url)
    except ValueError:
        return None
    if not host or host.replace(".", "").isdigit():
        return None
    sub, dom, suf = _parts(host)
    head = ".".join(x for x in (sub, dom) if x)
    path = p.path or "/"
    for _ in range(int(rng.integers(n_edits[0], n_edits[1] + 1))):
        target = "host" if (rng.random() < 0.7 or len(path) < 2) else "path"
        txt = head if target == "host" else path
        if len(txt) < 2:
            continue
        i = int(rng.integers(1, len(txt)))
        op = int(rng.integers(4))
        c = _NOISE_CHARS[int(rng.integers(len(_NOISE_CHARS)))]
        if op == 0 and txt[i] not in "./":
            txt = txt[:i] + c + txt[i + 1:]
        elif op == 1:
            txt = txt[:i] + c + txt[i:]
        elif op == 2 and txt[i] not in "./" and len(txt) > 3:
            txt = txt[:i] + txt[i + 1:]
        elif op == 3 and target == "host" and txt[i - 1] not in ".-" and txt[i] not in ".-":
            txt = txt[:i] + "-" + txt[i:]
        if target == "host":
            head = txt
        else:
            path = txt
    labels = head.split(".")
    if not head or any(not _valid_label(l) for l in labels):
        return None
    rec = normalize_url(_join(p, ui, _rebuild("", head, suf), port, path))
    return None if rec is None or rec["url_norm"] == url else rec["url_norm"]


def keywords_from(etld1s, top=30) -> list[str]:
    """Tu khoa combosquat lay tu thong ke phishing qua khu (token cua nhan domain tach theo '-')."""
    from collections import Counter
    cnt = Counter()
    for e in etld1s:
        lab = str(e).split(".")[0]
        if "-" in lab:
            cnt.update(t for t in lab.split("-") if len(t) >= 3 and t.isalpha())
    kws = [k for k, _ in cnt.most_common(top)]
    return kws if len(kws) >= 5 else DEFAULT_KEYWORDS
