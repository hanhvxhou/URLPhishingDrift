"""E3 - Quen robustness (thi nghiem quyet dinh). Giao thuc P2, nhan day du (B = 100%).

Cac buoc t = 0..T: t = 0 train tren W0 (2020Q1-Q2); buoc t cap nhat bang du lieu train cua quy thu t
(2020Q3 ... 2026Q1). Sau MOI buoc, danh gia tren heldout H_i va tap doi khang co dinh D_adv_i cua
MOI ky i (ca qua khu lan tuong lai) -> ma tran R_{t,i} va R^adv_{t,i}.

Chinh sach: U0 khong cap nhat | U1 train lai tich luy | U3 fine-tune chi du lieu moi |
            U4 experience replay | U5 EWC (online) | U8 fine-tune + adversarial training (F1-F6)
            U8-Fk: nhu U8 nhung BO ho Fk khoi huan luyen doi khang (E5, bo-ra-mot-ho)
            RACL  : RACL-URL = U8 + (A) adversarial exemplar replay + (B) robust distillation
                    + (C) nhieu ky tu khong gan ho nao.  Ablation: RACLnA, RACLnB, RACLnC.
            RACL-Fk: RACL-URL bo ho Fk (khoi huan luyen doi khang va buffer doi khang)
Nguong: chon tren val cua quy moi nhat (FPR 1% va 0,1%); U0 giu nguong cua W0.

Vi du (PowerShell):
  python experiments\\e3_gen_adv.py                                  # 1 lan, truoc tien
  python experiments\\run_e3.py --models bert --policies U0 U3 --seeds 0   # kiem tra nhanh huong ket qua
  python experiments\\run_e3.py                                      # tat ca (lau)
Ngat giua chung: chay lai cung lenh, se tiep tuc tu buoc da luu.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):          # console Windows (cp1252) khong in duoc Δ, ±
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3_attacks as A          # noqa: E402
import exp_config as C          # noqa: E402
import exp_data as D            # noqa: E402
import exp_metrics as X         # noqa: E402
from e3_gen_adv import adv_path  # noqa: E402
from e3_models import TorchCL, XGBCL  # noqa: E402

FEAT = ["url_norm", "host_ascii", "etld1", "tld", "is_ip", "is_idn", "has_userinfo", "length",
        "path_depth"]


# ----------------------------------------------------------------------------- du lieu
def build(data: Path, adv_file: Path, w0, extra=None):
    df = D.load(data)
    df = df[~df["quarter"].isin(C.LOCKED)].copy()
    df["task"] = np.where(df["quarter"].isin(w0), "W0", df["quarter"])
    tasks = ["W0"] + sorted(t for t in df["task"].unique() if t != "W0")
    adv = pd.read_csv(adv_file, low_memory=False)
    adv = adv[adv["task"].isin(tasks)]
    clean = df[df["split"] == "heldout"]
    root = (clean["path_depth"] == 0) & ~clean["url_norm"].astype(str).str.contains("?", regex=False)
    pool = pd.concat([
        clean[FEAT + ["label", "task"]].assign(set="clean", group=np.where(root, "root", "path"), seed=-1),
        adv[FEAT + ["label", "task"]].assign(seed=adv["seed_row_id"].to_numpy(),
            set=np.where(adv["kind"].to_numpy() == "transfer", "adv", "adv_rand"),
            group=adv["family"].to_numpy())],
        ignore_index=True)
    # E6: tap danh gia bo sung, chi cham diem (khong dung de train): NAME=PATH
    #   file co cot 'kind' (tap doi khang) -> chi lay 'transfer'; seed = seed_row_id + offset
    #   file khong co 'kind' (vd phishing OpenPhish) -> group 'all', seed = -1
    for k, (name, path) in enumerate(extra or []):
        e = pd.read_csv(path, low_memory=False)
        e = e[e["task"].isin(tasks)]
        if "kind" in e.columns:
            e = e[e["kind"] == "transfer"]
            e = e[FEAT + ["label", "task"]].assign(set=name, group=e["family"].to_numpy(),
                                                   seed=e["seed_row_id"].to_numpy() + 10_000_000 * (k + 1))
        else:
            e = e[FEAT + ["label", "task"]].assign(set=name, group="all", seed=-1)
        pool = pd.concat([pool, e], ignore_index=True)
    pool["task_idx"] = pool["task"].map({t: i for i, t in enumerate(tasks)}).astype(int)
    return df, tasks, pool


def task_rows(df, task, split):
    return df[(df["task"] == task) & (df["split"] == split)]


# ----------------------------------------------------------------------------- chi so
def metrics_rows(pool, s, thr1, thr01, step, train_task):
    """AUC cua tap doi khang = AUC giua diem bien the (phishing) va diem benign SACH cung ky:
    chi so khong phu thuoc nguong, tach bien dong do nguong khoi bien dong do mo hinh."""
    rows = []
    clean = pool["set"].to_numpy() == "clean"
    benign = {t: s[np.flatnonzero(clean & (pool["task"].to_numpy() == t) & (pool["label"].to_numpy() == 0))]
              for t in pool["task"].unique()}
    for (task, st), g in pool.groupby(["task", "set"], sort=False):
        idx = g.index.to_numpy()
        y, sc = g["label"].to_numpy(), s[idx]
        base = dict(step=step, train_task=train_task, task=task, set=st)
        bn = benign.get(task, np.zeros(0))

        def row(group, yy, ss):
            if st != "clean" and len(bn) and yy.sum():
                auc = X.roc_auc_score(np.r_[np.ones(len(ss)), np.zeros(len(bn))], np.r_[ss, bn])
            else:
                auc = X.roc_auc_score(yy, ss) if 0 < yy.sum() < len(yy) else np.nan
            r = dict(base, group=group, n=len(yy), n_pos=int(yy.sum()),
                     tpr1=(ss[yy == 1] > thr1).mean() if yy.sum() else np.nan,
                     tpr01=(ss[yy == 1] > thr01).mean() if yy.sum() else np.nan,
                     fpr1=(ss[yy == 0] > thr1).mean() if (1 - yy).sum() else np.nan,
                     auc=auc)
            return r
        rows.append(row("all", y, sc))
        for grp, gg in g.groupby("group"):
            j = gg.index.to_numpy()
            rows.append(row(grp, gg["label"].to_numpy(), s[j]))
        if st != "clean":       # worst-case: seed chi tinh la phat hien neu MOI bien the deu bi phat hien
            ws = pd.Series(sc, index=g["seed"].to_numpy()).groupby(level=0).min().to_numpy()
            rows.append(row("worst", np.ones(len(ws), dtype=int), ws))
    return rows


# ----------------------------------------------------------------------------- buffer (U4)
class Reservoir:
    """Buffer can bang lop, lay mau reservoir tren luong row_id train."""
    def __init__(self, size, seed):
        self.cap = size // 2
        self.items = {0: [], 1: []}
        self.seen = {0: 0, 1: 0}
        self.rng = np.random.default_rng(seed)

    def add(self, row_ids, labels):
        for r, l in zip(row_ids, labels):
            l = int(l)
            self.seen[l] += 1
            if len(self.items[l]) < self.cap:
                self.items[l].append(int(r))
            else:
                j = int(self.rng.integers(self.seen[l]))
                if j < self.cap:
                    self.items[l][j] = int(r)

    def ids(self):
        return self.items[0] + self.items[1]


class UrlReservoir:
    """Buffer bien the doi khang (phishing) cua cac quy truoc, lay mau reservoir (RACL-URL)."""
    def __init__(self, size, seed):
        self.cap, self.items, self.seen = size, [], 0
        self.rng = np.random.default_rng(seed + 991)

    def add(self, urls):
        for u in urls:
            self.seen += 1
            if len(self.items) < self.cap:
                self.items.append(u)
            else:
                j = int(self.rng.integers(self.seen))
                if j < self.cap:
                    self.items[j] = u


def racl_parts(policy):
    """RACL[nA|nB|nC][-Fk] -> (dung replay A, distill B, nhieu C, ho bi bo)."""
    base, _, excl = policy.partition("-")
    return ("nA" not in base, "nB" not in base, "nC" not in base, excl or None)


def adv_train_variants(phish_urls, rng, keywords, ratio=1.0, exclude=None):
    """U8: bien the doi khang (F1-F6, do sau 1-3 ngau nhien) cua phishing TRAIN quy moi.
    exclude = ho bi bo khoi huan luyen (thi nghiem bo-ra-mot-ho, chinh sach U8-Fk)."""
    pool = [f for f in A.FAMILIES if f != exclude]
    out = []
    n = int(round(ratio * len(phish_urls)))
    for u in rng.choice(np.asarray(phish_urls), size=n, replace=n > len(phish_urls)):
        rec = A.attack(u, A.random_chain(rng, int(rng.integers(1, 4)), pool), rng, keywords)
        if rec is not None:
            out.append(rec["url_norm"])
    return out


# ----------------------------------------------------------------------------- 1 lan chay
def run_one(model, policy, seed, df, tasks, pool, cache, cfgs, a, out, log):
    name = f"{model}_{policy}_s{seed}"
    mfile, nfile = out / "matrix" / f"{name}.csv", out / "matrix" / f"{name}_nfr.csv"
    ckfile = out / "ckpt" / f"{name}_last.pkl"
    T = len(tasks) - 1
    done = pd.read_csv(mfile)["step"].max() if mfile.exists() else -1
    if done >= T:
        log(f"bo qua {name} (xong)")
        return
    ck = None
    if done >= 0 and ckfile.exists():
        with open(ckfile, "rb") as f:
            ck = pickle.load(f)
        if ck["step"] != done:
            ck = None
    if ck is None:
        done = -1
        for f in (mfile, nfile):
            f.unlink(missing_ok=True)
    log(f"== {name}: bat dau tu buoc {done + 1}/{T}")
    rng = np.random.default_rng(1000 + seed)
    E3 = C.E3
    torch_model = model in ("cnn", "bert")
    cfg = cfgs[model]
    m = TorchCL(model, cfg, log) if torch_model else XGBCL(cfg, log)
    is_racl = policy.startswith("RACL")
    RC = E3["racl"]
    buf = Reservoir(RC["clean_buffer"] if is_racl else E3["buffer"], seed)
    advbuf = UrlReservoir(RC["adv_buffer"], seed)
    prev_correct, thr0 = None, None
    if ck is not None:
        if torch_model:
            m.load(ck["model"], seed)
        else:
            m.m = ck["model"]
        buf = ck["buffer"]
        advbuf = ck.get("advbuf", advbuf)
        prev_correct, thr0 = ck["prev_correct"], ck["thr0"]
        rng = ck["rng"]
    y_pool = pool["label"].to_numpy()

    for t in range(done + 1, T + 1):
        t0 = time.time()
        _cost_reset(torch_model)
        task = tasks[t]
        tr, va = task_rows(df, task, "train"), task_rows(df, task, "val")
        if a.max_train and len(tr) > a.max_train:
            tr = tr.sample(a.max_train, random_state=seed)
        # ---------------- cap nhat theo chinh sach
        if t == 0:
            if torch_model:
                init = out / "ckpt" / f"{model}_init_s{seed}.pkl"
                if init.exists():
                    with open(init, "rb") as f:
                        m.load(pickle.load(f), seed)
                    log(f"  t=0 nap mo hinh W0 da train ({init.name})")
                else:
                    m.new_model(seed).train(tr["url_norm"], tr["label"], va["url_norm"], va["label"],
                                            cfg["epochs"], cfg["lr"], seed)
                    with open(init, "wb") as f:
                        pickle.dump(m.state(), f)
                if policy == "U5":
                    m.update_fisher(tr["url_norm"].to_numpy(), tr["label"].to_numpy(),
                                    E3["fisher_n"], gamma=E3["ewc_gamma"], seed=seed)
            else:
                m.fit(cache["xgb_X"][tr["row_id"]], tr["label"].to_numpy(),
                      cache["xgb_X"][va["row_id"]], va["label"].to_numpy(), seed)
            buf.add(tr["row_id"], tr["label"])
            if is_racl:
                excl = racl_parts(policy)[3]
                kws0 = A.keywords_from(tr.loc[tr["label"] == 1, "etld1"])
                advbuf.add(adv_train_variants(tr.loc[tr["label"] == 1, "url_norm"].to_numpy(), rng, kws0,
                                              E3["adv_ratio"], exclude=excl))
        elif policy == "U0":
            pass
        elif policy == "U1":
            cum = df[(df["task"].isin(tasks[:t + 1])) & (df["split"] == "train")]
            if a.max_train and len(cum) > a.max_train * (t + 1):
                cum = cum.sample(a.max_train * (t + 1), random_state=seed)
            if torch_model:
                m.new_model(seed + 100 * t).train(cum["url_norm"], cum["label"], va["url_norm"],
                                                  va["label"], cfg["epochs"], cfg["lr"], seed)
            else:
                m.fit(cache["xgb_X"][cum["row_id"]], cum["label"].to_numpy(),
                      cache["xgb_X"][va["row_id"]], va["label"].to_numpy(), seed)
        elif is_racl:
            use_a, use_b, use_c, excl = racl_parts(policy)
            ft = E3["ft"][model]
            ph = tr.loc[tr["label"] == 1, "url_norm"].to_numpy()
            urls, ys = tr["url_norm"].to_numpy(), tr["label"].to_numpy()
            # (0) huan luyen doi khang tren phishing moi, nhu U8 (bo ho excl neu co)
            kws = A.keywords_from(df[(df["split"] == "train") & (df["label"] == 1) &
                                     df["task"].isin(tasks[:t])]["etld1"])
            av = adv_train_variants(ph, rng, kws, E3["adv_ratio"], exclude=excl)
            urls, ys = np.r_[urls, av], np.r_[ys, np.ones(len(av), dtype=int)]
            # (A) adversarial exemplar replay: buffer sach can bang lop + buffer doi khang cua qua khu
            if use_a:
                b = df.set_index("row_id").loc[buf.ids()]
                urls = np.r_[urls, b["url_norm"].to_numpy(), advbuf.items]
                ys = np.r_[ys, b["label"].to_numpy(), np.ones(len(advbuf.items), dtype=int)]
            # (C) nhieu ky tu khong gan voi ho nao, tren phishing moi
            if use_c:
                k = int(round(RC["noise_ratio"] * len(ph)))
                nz = [A.generic_noise(u, rng, RC["noise_edits"]) for u in rng.choice(ph, size=k)] if k else []
                nz = [u for u in nz if u]
                urls, ys = np.r_[urls, nz], np.r_[ys, np.ones(len(nz), dtype=int)]
            # (B) robust distillation: URL phishing qua khu bi bien doi -> giu dau ra cua mo hinh truoc
            d_urls, d_p = None, None
            if use_b:
                past_ph = df.set_index("row_id").loc[buf.items[1], "url_norm"].tolist() + list(advbuf.items)
                if past_ph:
                    pick = rng.choice(np.asarray(past_ph, dtype=object),
                                      size=min(RC["distill_n"], len(past_ph)), replace=False)
                    d_urls = [A.generic_noise(u, rng, RC["noise_edits"]) or u for u in pick]
                    d_p = m.predict_enc(m.encode(d_urls))      # mo hinh TRUOC cap nhat = giao vien
            log(f"  {policy}: moi {len(tr):,} + AT {len(av):,}" + (f" + replay {len(buf.ids()):,}/{len(advbuf.items):,}"
                if use_a else "") + (f" + nhieu {len(nz):,}" if use_c else "")
                + (f" | distill {len(d_urls or []):,}" if use_b else "") + (f" (bo {excl})" if excl else ""))
            m.train(urls, ys, va["url_norm"], va["label"], ft["epochs"], ft["lr"], seed + t,
                    select_best=False, distill_urls=d_urls, distill_p=d_p, lambda_d=RC["lambda_d"])
            buf.add(tr["row_id"], tr["label"])
            advbuf.add(av)
        else:
            ft = E3["ft"][model]
            urls, ys = tr["url_norm"].to_numpy(), tr["label"].to_numpy()
            if policy == "U4":
                b = df.set_index("row_id").loc[buf.ids()]
                urls = np.r_[urls, b["url_norm"].to_numpy()]
                ys = np.r_[ys, b["label"].to_numpy()]
            if policy.startswith("U8"):
                kws = A.keywords_from(df[(df["split"] == "train") & (df["label"] == 1) &
                                         df["task"].isin(tasks[:t])]["etld1"])
                excl = policy.split("-")[1] if "-" in policy else None
                av = adv_train_variants(tr.loc[tr["label"] == 1, "url_norm"].to_numpy(), rng, kws,
                                        E3["adv_ratio"], exclude=excl)
                urls, ys = np.r_[urls, av], np.r_[ys, np.ones(len(av), dtype=int)]
                log(f"  {policy}: them {len(av):,} bien the doi khang" + (f" (bo {excl})" if excl else ""))
            m.train(urls, ys, va["url_norm"], va["label"], ft["epochs"], ft["lr"], seed + t,
                    select_best=False, use_ewc=(policy == "U5"),
                    ewc_lambda=a.ewc_lambda.get(model, E3["ewc_lambda"][model]))
            if policy == "U5":
                m.update_fisher(tr["url_norm"].to_numpy(), tr["label"].to_numpy(), E3["fisher_n"],
                                gamma=E3["ewc_gamma"], seed=seed + t)
            if policy == "U4":
                buf.add(tr["row_id"], tr["label"])
        # ---------------- chi phi cap nhat (chi do, khong anh huong ket qua)
        if t > 0 and policy != "U0":
            n_fit = len(cum) if policy == "U1" else len(urls) if torch_model else len(tr)
            _cost_write(out, name, t, task, policy, model, n_fit, time.time() - t0, torch_model,
                        len(buf.ids()) if policy == "U4" or is_racl else 0,
                        len(advbuf.items) if is_racl else 0)
        # ---------------- du doan va nguong
        if policy == "U0" and t > 0 and f"u0_s_{name}" in cache:
            s, thr1, thr01 = cache[f"u0_s_{name}"], *thr0
        else:
            if torch_model:
                s = m.predict_enc(cache[f"{model}_enc"])
                vs = m.predict_enc(m.encode(va["url_norm"]))
            else:
                s = m.predict(cache["xgb_Xpool"])
                vs = m.predict(cache["xgb_X"][va["row_id"]])
            vy = va["label"].to_numpy()
            thr1, thr01 = X.thr_at_fpr(vy, vs, 0.01), X.thr_at_fpr(vy, vs, 0.001)
            if t == 0:
                thr0 = (thr1, thr01)
            if policy == "U0":
                thr1, thr01 = thr0              # U0 giu nguong cua W0
                cache[f"u0_s_{name}"] = s
        rows = metrics_rows(pool, s, thr1, thr01, t, task)
        correct = (s > thr1) == (y_pool == 1)
        seen = pool["task_idx"].to_numpy() <= t
        nfr = {"step": t, "train_task": task}
        for st in ("clean", "adv", "adv_rand"):
            nfr.update({f"nfr_{st}": np.nan, f"pfr_{st}": np.nan, f"n_{st}": 0})
        for st in ("clean", "adv", "adv_rand"):
            msk = seen & (pool["set"].to_numpy() == st)
            if prev_correct is not None and msk.any():
                nfr[f"nfr_{st}"] = float((prev_correct[msk] & ~correct[msk]).mean())
                nfr[f"pfr_{st}"] = float((~prev_correct[msk] & correct[msk]).mean())
            nfr[f"n_{st}"] = int(msk.sum())
        prev_correct = correct
        # ---------------- ghi ket qua + checkpoint
        R = pd.DataFrame(rows).assign(model=model, policy=policy, seed=seed, thr1=thr1, thr01=thr01)
        R.to_csv(mfile, mode="a", header=not mfile.exists(), index=False)
        pd.DataFrame([nfr]).to_csv(nfile, mode="a", header=not nfile.exists(), index=False)
        st = {"step": t, "buffer": buf, "advbuf": advbuf, "prev_correct": prev_correct, "thr0": thr0, "rng": rng,
              "model": m.state() if torch_model else m.m}
        with open(ckfile, "wb") as f:
            pickle.dump(st, f)
        a_clean = R[(R.set == "clean") & (R.group == "all") & (R.task == task)]["tpr1"]
        a_adv = R[(R.set == "adv") & (R.group == "all") & (R.task == task)]["tpr1"]
        if a.stop_after is not None and t >= a.stop_after:
            log(f"  dung sau buoc {t} (--stop-after)")
            return
        log(f"  t={t:2d} {task}: R_tt={a_clean.mean():.3f} Radv_tt={a_adv.mean():.3f} "
            f"NFR={nfr.get('nfr_clean', 0):.4f} ({time.time() - t0:.0f}s)")
    log(f"   xong {name}")


def _cost_reset(torch_model):
    if torch_model:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()


def _cost_write(out, name, t, task, policy, model, n_fit, sec, torch_model, n_buf, n_advbuf):
    """Ghi thoi gian cap nhat (gom ca sinh bien the doi khang / distill, KHONG gom danh gia),
    so dong huan luyen va bo nho GPU dinh vao out/cost/<name>.csv."""
    peak = np.nan
    if torch_model:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2 ** 20
    d = Path(out) / "cost"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{name}.csv"
    pd.DataFrame([{"model": model, "policy": policy, "step": t, "task": task, "n_fit": int(n_fit),
                   "update_sec": round(sec, 3), "gpu_peak_mb": peak, "replay_buffer": n_buf,
                   "adv_buffer": n_advbuf}]).to_csv(f, mode="a", header=not f.exists(), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.DATA_FILE))
    ap.add_argument("--adv", default=None, help="mac dinh: adv_<ten du lieu>.csv.gz canh file du lieu")
    ap.add_argument("--out", default=str(C.RESULTS.parent / "e3"))
    ap.add_argument("--models", nargs="+", default=["bert", "cnn", "xgb"])
    ap.add_argument("--policies", nargs="+", default=None, help="mac dinh theo exp_config.E3")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--w0", nargs="+", default=C.W0)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--bert-name", default=None)
    ap.add_argument("--max-train", type=int, default=0, help="gioi han dong train moi quy (0 = khong)")
    ap.add_argument("--stop-after", type=int, default=None, help=argparse.SUPPRESS)  # de test resume
    ap.add_argument("--ewc-lambda", type=float, default=None, help="ghi de lambda EWC cho moi mo hinh")
    ap.add_argument("--extra", nargs="+", default=[], metavar="TEN=FILE",
                    help="E6: tap danh gia bo sung, vd adv_strong=...csv.gz ext=...csv.gz ext_adv=...csv.gz")
    ap.add_argument("--init-from", default=None,
                    help="E6: thu muc ckpt chua <model>_init_s<seed>.pkl de dung lai mo hinh W0 (vd results/e3/ckpt)")
    a = ap.parse_args()
    a.ewc_lambda = {} if a.ewc_lambda is None else {k: a.ewc_lambda for k in ("cnn", "bert")}

    out = Path(a.out)
    for sub in ("matrix", "ckpt"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if a.init_from:
        import shutil
        for f in Path(a.init_from).glob("*_init_s*.pkl"):
            if not (out / "ckpt" / f.name).exists():
                shutil.copy2(f, out / "ckpt" / f.name)
    logf = open(out / "run_log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    data = Path(a.data)
    advf = Path(a.adv) if a.adv else adv_path(data)
    if not advf.exists():
        sys.exit(f"Chua co tap doi khang {advf}. Chay truoc: python experiments\\e3_gen_adv.py")
    cfgs = {k: dict(v) for k, v in C.MODELS.items()}
    if a.fast:
        cfgs["xgb"].update(n_estimators=100)
        cfgs["cnn"].update(epochs=1)
        cfgs["bert"].update(epochs=1)
    if a.bert_name:
        cfgs["bert"]["name"] = a.bert_name
    json.dump({"cfgs": cfgs, "E3": C.E3, "args": vars(a)}, open(out / "config_used.json", "w"),
              indent=2, default=str)

    extra = [tuple(x.split("=", 1)) for x in a.extra]
    for nm, p in extra:
        if not Path(p).exists():
            sys.exit(f"khong thay tap bo sung {nm}: {p}")
    df, tasks, pool = build(data, advf, a.w0, extra)
    log(f"{len(tasks)} ky ({tasks[0]}..{tasks[-1]}), pool danh gia {len(pool):,} URL "
        f"(sach {int((pool.set == 'clean').sum()):,}, doi khang transfer {int((pool.set == 'adv').sum()):,}, "
        f"rand {int((pool.set == 'adv_rand').sum()):,})"
        + "".join(f", {nm} {int((pool.set == nm).sum()):,}" for nm, _ in extra))
    cache = {}
    for model in a.models:
        pols = a.policies or C.E3["policies"][model]
        extra = ([f"U8-{f}" for f in A.FAMILIES] + ["RACL", "RACLnA", "RACLnB", "RACLnC"]
                 + [f"RACL-{f}" for f in A.FAMILIES]) if model != "xgb" else []
        allowed = C.E3["policies"][model] + extra
        pols = [p for p in pols if p in allowed]
        if model == "xgb":
            t0 = time.time()
            Xall = XGBCL.features(df)
            cache["xgb_X"] = _RowIndex(df["row_id"].to_numpy(), Xall)
            cache["xgb_Xpool"] = XGBCL.features(pool)
            log(f"dac trung lexical ({time.time() - t0:.0f}s)")
        else:
            t0 = time.time()
            cache[f"{model}_enc"] = TorchCL(model, cfgs[model], log).encode(pool["url_norm"])
            log(f"ma hoa pool cho {model} ({time.time() - t0:.0f}s)")
        for seed in a.seeds:
            for pol in pols:
                run_one(model, pol, seed, df, tasks, pool, cache, cfgs, a, out, log)
        for k in [k for k in cache if k.startswith(model) or k.startswith("u0_s_")]:
            del cache[k]
    log("HOAN TAT")


class _RowIndex:
    """Truy cap ma tran dac trung theo row_id: obj[row_ids] -> cac dong tuong ung."""
    def __init__(self, row_ids, X):
        self.pos = pd.Series(np.arange(len(row_ids)), index=row_ids)
        self.X = X

    def __getitem__(self, ids):
        return self.X[self.pos.loc[np.asarray(ids)].to_numpy()]


if __name__ == "__main__":
    main()
