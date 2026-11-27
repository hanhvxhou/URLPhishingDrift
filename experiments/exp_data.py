"""Nap du lieu va dung cac giao thuc chia cho E1/E2.

P0 - ngau nhien     : tron toan bo cac quy khong khoa, chia ngau nhien 70/10/20 (KHONG tach domain,
                       KHONG theo thoi gian) -> muc 'danh gia cao' ma nhieu bai dang lam.
P1 - tach domain    : train/val/heldout theo nhom eTLD+1 cua buoc 5, gop moi quy khong khoa.
P2 - theo thoi gian : train/val tu W0 (Q1-Q2/2020), test tren heldout cua TUNG quy sau do
                       (domain-disjoint + tuong lai). Day la giao thuc chinh.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import exp_config as C

USECOLS = ["url_norm", "label", "quarter", "split", "near_dup_train", "skeleton", "etld1",
           "host_ascii", "tld", "length", "path_depth", "is_ip", "is_idn", "has_userinfo"]


def load(path=C.DATA_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=USECOLS, low_memory=False)
    df["label"] = df["label"].astype(int)
    df["near_dup_train"] = df["near_dup_train"].astype(str).str.lower().eq("true")
    df = df.reset_index(drop=True)
    df["row_id"] = np.arange(len(df))
    return df


def protocols(df: pd.DataFrame, seed: int, include_locked: bool = False, w0=None) -> dict:
    """Tra ve {ten_giao_thuc: (train, val, {ten_tap_test: df})}."""
    locked = df["quarter"].isin(C.LOCKED)
    nl = df[~locked]
    out = {}

    # P2 - thoi gian
    w0 = nl["quarter"].isin(w0 or C.W0)
    tests = {"W0": nl[w0 & nl["split"].eq("heldout")]}            # cung thoi gian (tham chieu)
    for q in sorted(nl.loc[~w0, "quarter"].unique()):
        tests[q] = nl[(nl["quarter"] == q) & nl["split"].eq("heldout")]
    if include_locked:
        for q in C.LOCKED:
            tests[q] = df[(df["quarter"] == q) & df["split"].eq("locked_heldout")]
    out["P2"] = (nl[w0 & nl["split"].eq("train")], nl[w0 & nl["split"].eq("val")], tests)

    # P1 - tach domain, khong theo thoi gian
    out["P1"] = (nl[nl["split"].eq("train")], nl[nl["split"].eq("val")],
                 {"all": nl[nl["split"].eq("heldout")]})

    # P0 - ngau nhien (phan tang theo nhan)
    rng = np.random.default_rng(seed)
    part = np.empty(len(nl), dtype=object)
    for lab in (0, 1):
        idx = np.flatnonzero(nl["label"].to_numpy() == lab)
        rng.shuffle(idx)
        a = int(C.P0_FRACS[0] * len(idx))
        b = a + int(C.P0_FRACS[1] * len(idx))
        part[idx[:a]], part[idx[a:b]], part[idx[b:]] = "train", "val", "test"
    out["P0"] = (nl[part == "train"], nl[part == "val"], {"all": nl[part == "test"]})
    return out


def skeleton_seen(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """True neu khuon URL (cung nhan) cua dong test co trong TRAIN CUA GIAO THUC NAY.
    Dung de tinh ket qua tren tap 'strict' (loai near-duplicate theo chien dich)."""
    seen = set(zip(train["label"], train["skeleton"]))
    return np.fromiter((k in seen for k in zip(test["label"], test["skeleton"])),
                       dtype=bool, count=len(test))
