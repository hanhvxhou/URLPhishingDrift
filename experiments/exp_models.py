"""4 mo hinh cho E1/E2. Moi lop co fit(train, val, seed) va predict(df) -> diem xac suat phishing.

formal7 : Logistic Regression tren 7 dac trung hinh thuc (CPU)
xgb     : XGBoost tren dac trung lexical (CPU, moi luong)
cnn     : CNN-BiLSTM muc ky tu (GPU, bf16 AMP)
bert    : DistilBERT fine-tune (GPU, bf16 AMP). name="__tiny__" -> mo hinh nho ngau nhien de test offline.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import exp_features as F


def _seed_all(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _safe_auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else float("nan")


# ----------------------------------------------------------------------------- co dien
class Formal7LR:
    name = "formal7"

    def __init__(self, cache=None, **kw):
        self.cache = cache          # dict: "formal7" -> DataFrame theo row_id (tinh 1 lan)

    def _X(self, df):
        if self.cache is not None and "formal7" in self.cache:
            return self.cache["formal7"].loc[df["row_id"]].to_numpy()
        return F.formal7(df).to_numpy()

    def fit(self, train, val, seed, log=print):
        self.m = make_pipeline(StandardScaler(),
                               LogisticRegression(max_iter=2000, C=1.0, random_state=seed))
        self.m.fit(self._X(train), train["label"].to_numpy())
        log(f"  formal7 val AUC={_safe_auc(val['label'], self.predict(val)):.4f}")
        return self

    def predict(self, df):
        return self.m.predict_proba(self._X(df))[:, 1]


class XGBLex:
    name = "xgb"

    def __init__(self, cache=None, **kw):
        self.cache, self.kw = cache, kw

    def _X(self, df):
        if self.cache is not None and "lexical" in self.cache:
            return self.cache["lexical"].loc[df["row_id"]].to_numpy(dtype=np.float32)
        return F.lexical(df).to_numpy(dtype=np.float32)

    def fit(self, train, val, seed, log=print):
        import xgboost as xgb
        kw = dict(self.kw)
        es = kw.pop("early_stopping_rounds", 50)
        self.m = xgb.XGBClassifier(tree_method="hist", n_jobs=-1, random_state=seed,
                                   eval_metric="auc", early_stopping_rounds=es, **kw)
        self.m.fit(self._X(train), train["label"].to_numpy(),
                   eval_set=[(self._X(val), val["label"].to_numpy())], verbose=False)
        log(f"  xgb best_iter={self.m.best_iteration} val AUC={self.m.best_score:.4f}")
        return self

    def predict(self, df):
        return self.m.predict_proba(self._X(df))[:, 1]


# ----------------------------------------------------------------------------- torch helpers
def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _autocast(dev):
    import torch
    if dev.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


def _batches(n, bs, rng=None):
    idx = rng.permutation(n) if rng is not None else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def _balanced_pos_weight(y):
    pos = max(1, int(y.sum()))
    return (len(y) - pos) / pos


# ----------------------------------------------------------------------------- CNN-BiLSTM
def char_encode(urls, max_len):
    """Ky tu ASCII in duoc 32..126 -> 2..96; ky tu khac -> 1; dem -> 0. Cat phan duoi neu qua dai."""
    out = np.zeros((len(urls), max_len), dtype=np.int64)
    for i, u in enumerate(urls):
        b = np.frombuffer(u[:max_len].encode("utf-8", "replace")[:max_len], dtype=np.uint8)
        ids = b.astype(np.int64) - 30
        ids[(b < 32) | (b > 126)] = 1
        out[i, :len(ids)] = ids
    return out


def _build_cnn(cfg):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(98, cfg["emb"], padding_idx=0)
            self.convs = nn.ModuleList(nn.Conv1d(cfg["emb"], cfg["conv"], k, padding=k // 2)
                                       for k in cfg["kernels"])
            self.lstm = nn.LSTM(cfg["conv"] * len(cfg["kernels"]), cfg["lstm"],
                                batch_first=True, bidirectional=True)
            self.drop = nn.Dropout(cfg["dropout"])
            self.head = nn.Sequential(nn.Linear(4 * cfg["lstm"], 128), nn.ReLU(),
                                      nn.Dropout(cfg["dropout"]), nn.Linear(128, 1))

        def forward(self, x):
            mask = (x > 0).unsqueeze(-1).float()
            h = self.emb(x).transpose(1, 2)
            h = torch.cat([torch.relu(c(h)) for c in self.convs], 1).transpose(1, 2)
            h, _ = self.lstm(self.drop(h))
            h = h.float()
            mx = (h - (1 - mask) * 1e4).max(1).values
            mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            return self.head(torch.cat([mx, mean], 1)).squeeze(-1)

    return Net()


class CharCNNBiLSTM:
    name = "cnn"

    def __init__(self, cache=None, **cfg):
        self.cfg = cfg

    def _enc(self, df):
        return char_encode(df["url_norm"].astype(str).tolist(), self.cfg["max_len"])

    def _scores(self, X, bs=1024):
        import torch
        self.net.eval()
        out = []
        with torch.no_grad():
            for b in _batches(len(X), bs):
                xb = torch.from_numpy(X[b]).to(self.dev, non_blocking=True)
                with _autocast(self.dev):
                    out.append(torch.sigmoid(self.net(xb).float()).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def fit(self, train, val, seed, log=print):
        import torch
        _seed_all(seed)
        self.dev = _device()
        cfg = self.cfg
        Xtr, ytr = self._enc(train), train["label"].to_numpy().astype(np.float32)
        Xva, yva = self._enc(val), val["label"].to_numpy()
        self.net = _build_cnn(cfg).to(self.dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
        steps = cfg["epochs"] * math.ceil(len(Xtr) / cfg["batch"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=max(1, steps))
        lossf = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(_balanced_pos_weight(ytr), device=self.dev))
        rng = np.random.default_rng(seed)
        best, best_state = -1.0, None
        for ep in range(cfg["epochs"]):
            self.net.train()
            t0, tot = time.time(), 0.0
            for b in _batches(len(Xtr), cfg["batch"], rng):
                xb = torch.from_numpy(Xtr[b]).to(self.dev, non_blocking=True)
                yb = torch.from_numpy(ytr[b]).to(self.dev, non_blocking=True)
                with _autocast(self.dev):
                    logit = self.net(xb)
                loss = lossf(logit.float(), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += loss.item() * len(b)
            auc = _safe_auc(yva, self._scores(Xva))
            log(f"  cnn ep{ep + 1}/{cfg['epochs']} loss={tot / len(Xtr):.4f} val AUC={auc:.4f} "
                f"({time.time() - t0:.0f}s)")
            if auc > best or best_state is None:
                best, best_state = auc, copy.deepcopy(self.net.state_dict())
        self.net.load_state_dict(best_state)
        return self

    def predict(self, df):
        return self._scores(self._enc(df))


# ----------------------------------------------------------------------------- DistilBERT
class _TinyCharTok:
    """Tokenizer ky tu toi gian cho che do __tiny__ (khong can tai tu Hugging Face)."""
    def __call__(self, texts, max_len):
        ids = char_encode(texts, max_len - 1) + 1          # 0 = pad, 1 = [CLS]
        ids[ids == 1] = 2
        ids = np.concatenate([np.ones((len(texts), 1), dtype=np.int64), ids], 1)
        return ids, (ids > 0).astype(np.int64)


class DistilBERTClf:
    name = "bert"

    def __init__(self, cache=None, **cfg):
        self.cfg = cfg

    def _load(self):
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                                  DistilBertConfig, DistilBertForSequenceClassification)
        if self.cfg["name"] == "__tiny__":
            conf = DistilBertConfig(vocab_size=100, dim=64, hidden_dim=128, n_layers=2, n_heads=2,
                                    max_position_embeddings=self.cfg["max_len"], num_labels=1)
            self.tok, self.model = _TinyCharTok(), DistilBertForSequenceClassification(conf)
        else:
            hf = AutoTokenizer.from_pretrained(self.cfg["name"])
            self.tok = lambda texts, L: (lambda e: (e["input_ids"], e["attention_mask"]))(
                hf(texts, truncation=True, max_length=L, padding="max_length", return_tensors="np"))
            self.model = AutoModelForSequenceClassification.from_pretrained(self.cfg["name"],
                                                                            num_labels=1)

    def _enc(self, df):
        ids, att = self.tok(df["url_norm"].astype(str).tolist(), self.cfg["max_len"])
        return np.asarray(ids, dtype=np.int64), np.asarray(att, dtype=np.int64)

    def _scores(self, enc):
        import torch
        ids, att = enc
        self.model.eval()
        out = []
        with torch.no_grad():
            for b in _batches(len(ids), self.cfg["eval_batch"]):
                with _autocast(self.dev):
                    lg = self.model(input_ids=torch.from_numpy(ids[b]).to(self.dev),
                                    attention_mask=torch.from_numpy(att[b]).to(self.dev)).logits
                out.append(torch.sigmoid(lg.float().squeeze(-1)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def fit(self, train, val, seed, log=print):
        import torch
        _seed_all(seed)
        self.dev = _device()
        cfg = self.cfg
        self._load()
        self.model.to(self.dev)
        tr, va = self._enc(train), self._enc(val)
        ytr, yva = train["label"].to_numpy().astype(np.float32), val["label"].to_numpy()
        no_decay = ("bias", "LayerNorm.weight", "layer_norm")
        groups = [{"params": [p for n, p in self.model.named_parameters()
                              if not any(k in n for k in no_decay)], "weight_decay": cfg["weight_decay"]},
                  {"params": [p for n, p in self.model.named_parameters()
                              if any(k in n for k in no_decay)], "weight_decay": 0.0}]
        opt = torch.optim.AdamW(groups, lr=cfg["lr"])
        steps = cfg["epochs"] * math.ceil(len(ytr) / cfg["batch"])
        warm = int(cfg["warmup"] * steps)
        sched = torch.optim.lr_scheduler.LambdaLR(        # warmup tuyen tinh roi giam tuyen tinh
            opt, lambda s: (s + 1) / max(1, warm) if s < warm
            else max(0.0, (steps - s) / max(1, steps - warm)))
        lossf = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(_balanced_pos_weight(ytr), device=self.dev))
        rng = np.random.default_rng(seed)
        best, best_state = -1.0, None
        for ep in range(cfg["epochs"]):
            self.model.train()
            t0, tot, nb = time.time(), 0.0, 0
            for b in _batches(len(ytr), cfg["batch"], rng):
                with _autocast(self.dev):
                    lg = self.model(input_ids=torch.from_numpy(tr[0][b]).to(self.dev),
                                    attention_mask=torch.from_numpy(tr[1][b]).to(self.dev)).logits
                loss = lossf(lg.float().squeeze(-1), torch.from_numpy(ytr[b]).to(self.dev))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot, nb = tot + loss.item(), nb + 1
                if nb % 500 == 0:
                    log(f"    bert ep{ep + 1} step {nb} loss={tot / nb:.4f}")
            auc = _safe_auc(yva, self._scores(va))
            log(f"  bert ep{ep + 1}/{cfg['epochs']} loss={tot / max(1, nb):.4f} val AUC={auc:.4f} "
                f"({time.time() - t0:.0f}s)")
            if auc > best or best_state is None:
                best = auc
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(best_state)
        return self

    def predict(self, df):
        return self._scores(self._enc(df))


REGISTRY = {"formal7": Formal7LR, "xgb": XGBLex, "cnn": CharCNNBiLSTM, "bert": DistilBERTClf}
