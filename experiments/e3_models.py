"""Mo hinh cho hoc lien tuc (E3).

TorchCL  : CNN-BiLSTM hoac DistilBERT, ho tro train tu dau, fine-tune tiep, phat EWC.
XGBCL    : XGBoost, chi train lai tu dau (U0, U1) theo giao thuc.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import exp_features as F
from exp_models import (_TinyCharTok, _autocast, _balanced_pos_weight, _batches, _build_cnn,
                        _device, _seed_all, char_encode)


def _auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else float("nan")


class TorchCL:
    def __init__(self, kind: str, cfg: dict, log=print):
        self.kind, self.cfg, self.log = kind, cfg, log
        self.dev = _device()
        self.tok = None
        self.net = None
        self.ewc_F, self.ewc_star = None, None

    # ------------------------------------------------------------------ dung mo hinh
    def new_model(self, seed: int):
        import torch
        _seed_all(seed)
        if self.kind == "cnn":
            self.net = _build_cnn(self.cfg)
        else:
            from transformers import (AutoModelForSequenceClassification, DistilBertConfig,
                                      DistilBertForSequenceClassification)
            if self.cfg["name"] == "__tiny__":
                conf = DistilBertConfig(vocab_size=100, dim=64, hidden_dim=128, n_layers=2, n_heads=2,
                                        max_position_embeddings=self.cfg["max_len"], num_labels=1)
                self.net = DistilBertForSequenceClassification(conf)
            else:
                self.net = AutoModelForSequenceClassification.from_pretrained(self.cfg["name"],
                                                                              num_labels=1)
        self.net.to(self.dev)
        return self

    def _ensure_tok(self):
        if self.tok is not None or self.kind == "cnn":
            return
        if self.cfg["name"] == "__tiny__":
            self.tok = _TinyCharTok()
        else:
            from transformers import AutoTokenizer
            hf = AutoTokenizer.from_pretrained(self.cfg["name"])
            self.tok = lambda texts, L: (lambda e: (e["input_ids"], e["attention_mask"]))(
                hf(texts, truncation=True, max_length=L, padding="max_length", return_tensors="np"))

    def encode(self, urls) -> tuple:
        urls = list(map(str, urls))
        if self.kind == "cnn":
            return (char_encode(urls, self.cfg["max_len"]),)
        self._ensure_tok()
        ids, att = self.tok(urls, self.cfg["max_len"])
        return np.asarray(ids, dtype=np.int64), np.asarray(att, dtype=np.int64)

    def _logits(self, arrs, idx):
        import torch
        xs = [torch.from_numpy(a[idx]).to(self.dev, non_blocking=True) for a in arrs]
        if self.kind == "cnn":
            return self.net(xs[0])
        return self.net(input_ids=xs[0], attention_mask=xs[1]).logits.squeeze(-1)

    # ------------------------------------------------------------------ du doan
    def predict_enc(self, arrs, bs=None) -> np.ndarray:
        import torch
        bs = bs or (1024 if self.kind == "cnn" else self.cfg.get("eval_batch", 512))
        self.net.eval()
        out = []
        with torch.no_grad():
            for b in _batches(len(arrs[0]), bs):
                with _autocast(self.dev):
                    out.append(torch.sigmoid(self._logits(arrs, b).float()).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    # ------------------------------------------------------------------ train
    def train(self, urls, y, val_urls, val_y, epochs: int, lr: float, seed: int,
              batch: int | None = None, select_best: bool = True, use_ewc: bool = False,
              ewc_lambda: float = 0.0, distill_urls=None, distill_p=None, lambda_d: float = 0.0):
        """distill_urls / distill_p: robust distillation (RACL-URL) - moi lo train kem 1 lo nho cac URL
        bi bien doi, ep dau ra cua mo hinh moi gan xac suat cua mo hinh TRUOC khi cap nhat."""
        import torch
        y = np.asarray(y, dtype=np.float32)
        X = self.encode(urls)
        dist_on = distill_urls is not None and len(distill_urls) and lambda_d > 0
        if dist_on:
            XD = self.encode(distill_urls)
            PD = np.asarray(distill_p, dtype=np.float32)
            drng = np.random.default_rng(seed + 7)
        V = self.encode(val_urls) if val_urls is not None and len(val_urls) else None
        batch = batch or self.cfg["batch"]
        no_decay = ("bias", "LayerNorm.weight", "layer_norm")
        params = list(self.net.named_parameters())
        wd = self.cfg.get("weight_decay", 1e-4)
        opt = torch.optim.AdamW([
            {"params": [p for n, p in params if not any(k in n for k in no_decay)], "weight_decay": wd},
            {"params": [p for n, p in params if any(k in n for k in no_decay)], "weight_decay": 0.0}],
            lr=lr)
        steps = max(1, epochs * math.ceil(len(y) / batch))
        warm = int(self.cfg.get("warmup", 0.06) * steps)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / max(1, warm) if s < warm
            else max(0.0, (steps - s) / max(1, steps - warm)))
        lossf = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(_balanced_pos_weight(y), device=self.dev))
        ewc_on = use_ewc and self.ewc_F is not None and ewc_lambda > 0
        if ewc_on:
            names = [n for n, p in params if n in self.ewc_F]
        rng = np.random.default_rng(seed)
        best, best_state = -1.0, None
        for ep in range(epochs):
            self.net.train()
            t0, tot, nb = time.time(), 0.0, 0
            for b in _batches(len(y), batch, rng):
                with _autocast(self.dev):
                    lg = self._logits(X, b)
                loss = lossf(lg.float(), torch.from_numpy(y[b]).to(self.dev))
                if dist_on:
                    di = drng.integers(0, len(PD), max(1, len(b) // 2))
                    with _autocast(self.dev):
                        ld = self._logits(XD, di)
                    loss = loss + lambda_d * torch.nn.functional.binary_cross_entropy_with_logits(
                        ld.float(), torch.from_numpy(PD[di]).to(self.dev))
                if ewc_on:
                    pen = 0.0
                    pd_ = dict(params)
                    for n in names:
                        pen = pen + (self.ewc_F[n] * (pd_[n] - self.ewc_star[n]) ** 2).sum()
                    loss = loss + 0.5 * ewc_lambda * pen
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
                tot, nb = tot + loss.item(), nb + 1
            msg = f"    {self.kind} ep{ep + 1}/{epochs} n={len(y):,} loss={tot / max(1, nb):.4f}"
            if V is not None and (select_best and epochs > 1 or ep == epochs - 1):
                auc = _auc(np.asarray(val_y), self.predict_enc(V))
                msg += f" val AUC={auc:.4f}"
                if select_best and epochs > 1 and auc > best:
                    best = auc
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            self.log(msg + f" ({time.time() - t0:.0f}s)")
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    # ------------------------------------------------------------------ EWC (online)
    def update_fisher(self, urls, y, n: int = 2000, bs: int = 16, gamma: float = 0.9, seed: int = 0):
        """Fisher thuc nghiem (binh phuong gradient theo lo nho), chuan hoa trung binh = 1,
        cong don co suy giam gamma; theta* = tham so hien tai."""
        import torch
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(y))[:n]
        X = self.encode(np.asarray(urls)[idx])
        yy = np.asarray(y, dtype=np.float32)[idx]
        lossf = torch.nn.BCEWithLogitsLoss()
        Fn = {n_: torch.zeros_like(p) for n_, p in self.net.named_parameters() if p.requires_grad}
        self.net.eval()
        nb = 0
        # cuDNN khong cho backward qua LSTM o che do eval -> tat cuDNN trong luc tinh Fisher
        with torch.backends.cudnn.flags(enabled=False):
            for b in _batches(len(yy), bs):
                self.net.zero_grad(set_to_none=True)
                with _autocast(self.dev):
                    lg = self._logits(X, b)
                lossf(lg.float(), torch.from_numpy(yy[b]).to(self.dev)).backward()
                for n_, p in self.net.named_parameters():
                    if p.grad is not None and n_ in Fn:
                        Fn[n_] += p.grad.detach() ** 2
                nb += 1
        mean = torch.stack([v.sum() for v in Fn.values()]).sum() / sum(v.numel() for v in Fn.values())
        for n_ in Fn:
            Fn[n_] = Fn[n_] / max(nb, 1) / (mean / max(nb, 1) + 1e-12)
        if self.ewc_F is None:
            self.ewc_F = Fn
        else:
            self.ewc_F = {n_: gamma * self.ewc_F[n_] + Fn[n_] for n_ in Fn}
        self.ewc_star = {n_: p.detach().clone() for n_, p in self.net.named_parameters() if n_ in Fn}
        self.net.zero_grad(set_to_none=True)

    # ------------------------------------------------------------------ luu / nap
    def state(self) -> dict:
        s = {"net": {k: v.detach().cpu() for k, v in self.net.state_dict().items()}}
        if self.ewc_F is not None:
            s["ewc_F"] = {k: v.cpu() for k, v in self.ewc_F.items()}
            s["ewc_star"] = {k: v.cpu() for k, v in self.ewc_star.items()}
        return s

    def load(self, s: dict, seed: int):
        if self.net is None:
            self.new_model(seed)
        self.net.load_state_dict(s["net"])
        self.net.to(self.dev)
        if "ewc_F" in s:
            self.ewc_F = {k: v.to(self.dev) for k, v in s["ewc_F"].items()}
            self.ewc_star = {k: v.to(self.dev) for k, v in s["ewc_star"].items()}
        else:
            self.ewc_F = self.ewc_star = None
        return self


class XGBCL:
    kind = "xgb"

    def __init__(self, cfg: dict, log=print):
        self.cfg, self.log, self.m = dict(cfg), log, None

    @staticmethod
    def features(df: pd.DataFrame) -> np.ndarray:
        return F.lexical(df).to_numpy(dtype=np.float32)

    def fit(self, X, y, Xv, yv, seed):
        import xgboost as xgb
        kw = dict(self.cfg)
        es = kw.pop("early_stopping_rounds", 50)
        self.m = xgb.XGBClassifier(tree_method="hist", n_jobs=-1, random_state=seed,
                                   eval_metric="auc", early_stopping_rounds=es, **kw)
        self.m.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
        self.log(f"    xgb n={len(y):,} best_iter={self.m.best_iteration} val AUC={self.m.best_score:.4f}")
        return self

    def predict(self, X):
        return self.m.predict_proba(X)[:, 1]
