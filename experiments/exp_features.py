"""Dac trung cho mo hinh co dien: 7 dac trung hinh thuc va bo dac trung lexical cho XGBoost."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

KEYWORDS = ("login", "signin", "verify", "account", "secure", "update", "confirm", "password",
            "bank", "wallet", "auth", "support", "billing", "payment", "webscr", "session")
_HEX = re.compile(r"[0-9a-f]{8,}")
_TOK = re.compile(r"[a-z0-9]+")
_VOWEL = set("aeiou")


def formal7(df: pd.DataFrame) -> pd.DataFrame:
    """7 dac trung hinh thuc (giong s06 L9) - baseline do shortcut cau truc."""
    u = df["url_norm"].astype(str)
    return pd.DataFrame({
        "loglen": np.log1p(df["length"].to_numpy()),
        "path_depth": df["path_depth"].to_numpy(),
        "root": ((df["path_depth"] == 0) & ~u.str.contains("?", regex=False)).astype(int).to_numpy(),
        "www": df["host_ascii"].astype(str).str.startswith("www.").astype(int).to_numpy(),
        "https": u.str.startswith("https").astype(int).to_numpy(),
        "query": u.str.contains("?", regex=False).astype(int).to_numpy(),
        "com": df["tld"].eq("com").astype(int).to_numpy()})


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def _max_run(s: str, pred) -> int:
    best = cur = 0
    for ch in s:
        cur = cur + 1 if pred(ch) else 0
        best = max(best, cur)
    return best


def _lex_one(url: str, host: str, etld1: str) -> list:
    rest = url.split("://", 1)[-1]
    path_q = rest[len(rest.split("/", 1)[0]):] if "/" in rest else ""
    path, _, query = path_q.partition("?")
    sub = host[: -len(etld1)].rstrip(".") if host.endswith(etld1) else ""
    label0 = etld1.split(".")[0] if etld1 else ""
    toks = _TOK.findall(url.lower())
    letters = [c for c in host if c.isalpha()]
    return [
        len(url), len(host), len(path), len(query), len(sub), len(label0),
        host.count("."), host.count("-"), sub.count(".") + (1 if sub else 0),
        sum(c.isdigit() for c in url), sum(c.isdigit() for c in host) / max(1, len(host)),
        url.count("-"), url.count("_"), url.count("="), url.count("&"), url.count("%"),
        url.count("~"), url.count("+"), url.count("@"), url.count("//") - 1,
        path.count("/"), len([p for p in query.split("&") if p]),
        _entropy(host), _entropy(path), _entropy(label0),
        max((len(t) for t in toks), default=0), np.mean([len(t) for t in toks]) if toks else 0,
        (sum(c in _VOWEL for c in letters) / len(letters)) if letters else 0,
        _max_run(host, lambda c: c.isalpha() and c not in _VOWEL),
        _max_run(host, str.isdigit),
        1 if _HEX.search(url.lower()) else 0,
        sum(k in url.lower() for k in KEYWORDS),
        sum(c.isupper() for c in path) / max(1, len(path)),
        1 if url.startswith("https") else 0, 1 if host.startswith("www.") else 0,
        len(etld1.split(".")) - 1,
    ]


LEX_NAMES = ["url_len", "host_len", "path_len", "query_len", "sub_len", "sld_len", "host_dots",
             "host_hyph", "n_sub", "url_digits", "host_digit_ratio", "n_hyph", "n_under", "n_eq",
             "n_amp", "n_pct", "n_tilde", "n_plus", "n_at", "n_dslash", "n_slash", "n_params",
             "ent_host", "ent_path", "ent_sld", "max_tok", "mean_tok", "vowel_ratio",
             "max_cons_run", "max_digit_run", "has_hex", "n_kw", "upper_ratio_path", "https",
             "www", "suffix_parts"]


def lexical(df: pd.DataFrame) -> pd.DataFrame:
    rows = [_lex_one(u, h, e) for u, h, e in zip(df["url_norm"].astype(str),
                                                   df["host_ascii"].astype(str),
                                                   df["etld1"].astype(str))]
    X = pd.DataFrame(rows, columns=LEX_NAMES, index=df.index)
    X["is_ip"] = df["is_ip"].astype(str).str.lower().eq("true").astype(int)
    X["is_idn"] = df["is_idn"].astype(str).str.lower().eq("true").astype(int)
    X["has_userinfo"] = df["has_userinfo"].astype(str).str.lower().eq("true").astype(int)
    X["path_depth"] = df["path_depth"]
    return X
