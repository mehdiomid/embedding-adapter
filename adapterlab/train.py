"""Contrastive (InfoNCE) training of an adapter on cached embeddings.

Each training step, for a batch of B queries:
  * one positive per query, sampled from its relevant docs
  * n_hard hard negatives per query, sampled from docs the *raw* embeddings rank at
    positions [hard_lo, hard_hi) that are not labeled relevant (skipping the very top,
    where unlabeled-but-relevant docs are most likely)
  * every candidate in the batch acts as a negative for every query (in-batch negatives),
    except candidates labeled relevant to that query, which are masked out
  * loss = cross-entropy of the softmax over cosine(q', candidate) / temperature
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Set

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import evaluate, mean_metrics
from .models import build_adapter


@dataclass
class TrainConfig:
    kind: str = "residual"          # residual | linear_residual | full_linear
    rank: int = 128
    dropout: float = 0.1
    symmetric: bool = False         # also pass documents through the adapter
    lr: float = 3e-4
    weight_decay: float = 0.01
    temperature: float = 0.05
    batch_size: int = 128
    n_hard: int = 5
    max_epochs: int = 100
    patience: int = 6
    fixed_epochs: Optional[int] = None  # train exactly this many epochs, no early stopping
    stay_close: float = 0.0         # weight of mean(1 - cos(q', e)) penalty
    n_pos: int = 1                  # positives sampled per query per step (multi-positive InfoNCE)
    input_noise: float = 0.0        # Gaussian noise on input embeddings during training (fraction of norm)
    warmup_steps: int = 50
    seed: int = 0

    def short(self) -> str:
        return (f"{self.kind}{'-sym' if self.symmetric else ''} r={self.rank} "
                f"tau={self.temperature} lr={self.lr} wd={self.weight_decay} do={self.dropout} "
                f"lam={self.stay_close} npos={self.n_pos} noise={self.input_noise} seed={self.seed}")


@dataclass
class TrainData:
    Q: np.ndarray                    # (n, d) raw query embeddings
    pos: List[np.ndarray]            # relevant doc indices per query
    ignore: List[Set[int]]           # docs never used as negatives for this query (superset of pos)
    hard: List[np.ndarray] = field(default_factory=list)

    def subset(self, idx: Sequence[int]) -> "TrainData":
        idx = list(idx)
        return TrainData(self.Q[idx], [self.pos[i] for i in idx], [self.ignore[i] for i in idx],
                         [self.hard[i] for i in idx] if self.hard else [])


@dataclass
class EvalData:
    Q: np.ndarray
    rels: List[Dict[int, int]]
    exclude: Optional[List[Set[int]]] = None


def mine_hard_negatives(data: TrainData, D: np.ndarray, lo: int = 30, hi: int = 100,
                        seed: int = 0) -> TrainData:
    scores = data.Q @ D.T
    order = np.argsort(-scores, axis=1)[:, : hi + 200]
    rng = np.random.default_rng(seed)
    hard = []
    for i in range(len(data.Q)):
        ranked = [int(d) for d in order[i] if int(d) not in data.ignore[i]]
        pool = np.array(ranked[lo:hi], dtype=np.int64)
        if len(pool) == 0:  # tiny corpora: fall back to random non-relevant docs
            cand = np.setdiff1d(np.arange(D.shape[0]), np.fromiter(data.ignore[i], dtype=np.int64))
            pool = rng.choice(cand, size=min(50, len(cand)), replace=False)
        hard.append(pool)
    data.hard = hard
    return data


@torch.no_grad()
def encode(model: Optional[torch.nn.Module], X: np.ndarray, batch: int = 4096) -> np.ndarray:
    if model is None:
        return X
    model.eval()
    out = [model(torch.from_numpy(X[i:i + batch])).numpy() for i in range(0, len(X), batch)]
    return np.concatenate(out).astype(np.float32)


def score(model, Q: np.ndarray, D: np.ndarray, symmetric: bool = False,
          D_enc: Optional[np.ndarray] = None) -> np.ndarray:
    q = encode(model, Q)
    if D_enc is None:
        D_enc = encode(model, D) if (model is not None and symmetric) else D
    return q @ D_enc.T


def eval_ndcg(model, ev: EvalData, D: np.ndarray, symmetric: bool) -> float:
    return mean_metrics(evaluate(score(model, ev.Q, D, symmetric), ev.rels, ev.exclude))["ndcg@10"]


def blend(adapted: np.ndarray, raw: np.ndarray, alpha: float) -> np.ndarray:
    """normalize(alpha * adapter(x) + (1 - alpha) * x): still a single adapter, one that can
    choose how far to move from the original embedding (alpha=1 is the plain adapter)."""
    v = alpha * adapted + (1 - alpha) * raw
    return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)


def blended_scores(Qa: np.ndarray, Q: np.ndarray, Da: Optional[np.ndarray], D: np.ndarray,
                   alpha: float) -> np.ndarray:
    """Scores for blended queries (and blended docs when Da is given, i.e. symmetric)."""
    d = D if Da is None else blend(Da, D, alpha)
    return blend(Qa, Q, alpha) @ d.T


@dataclass
class TrainResult:
    model: torch.nn.Module
    config: TrainConfig
    best_epoch: int
    best_dev: float
    history: List[dict]

    def summary(self) -> dict:
        return {"config": asdict(self.config), "best_epoch": self.best_epoch,
                "best_dev_ndcg@10": self.best_dev, "history": self.history}


def train_adapter(D: np.ndarray, train: TrainData, dev: EvalData, cfg: TrainConfig,
                  train_eval: Optional[EvalData] = None, verbose: bool = False) -> TrainResult:
    assert train.hard, "call mine_hard_negatives first"
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    n, dim = train.Q.shape
    model = build_adapter(cfg.kind, dim, cfg.rank, cfg.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg.warmup_steps))

    Q_t = torch.from_numpy(train.Q)
    D_t = torch.from_numpy(D)
    ignore_mat = np.zeros((n, D.shape[0]), dtype=bool)
    for i, ig in enumerate(train.ignore):
        ignore_mat[i, list(ig)] = True

    def snapshot(epoch: int, loss: float) -> dict:
        row = {"epoch": epoch, "loss": loss, "dev_ndcg@10": eval_ndcg(model, dev, D, cfg.symmetric)}
        if train_eval is not None:
            row["train_ndcg@10"] = eval_ndcg(model, train_eval, D, cfg.symmetric)
        return row

    history = [snapshot(0, float("nan"))]
    best_dev, best_epoch, best_state = history[0]["dev_ndcg@10"], 0, copy.deepcopy(model.state_dict())
    epochs = cfg.fixed_epochs if cfg.fixed_epochs is not None else cfg.max_epochs
    bad = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n)
        losses = []
        for start in range(0, n, cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            b = len(idx)
            # up to n_pos positives per query; each is scored against all of that query's
            # negatives (every candidate not labeled relevant to it)
            pos_lists = [rng.choice(train.pos[i], size=min(cfg.n_pos, len(train.pos[i])), replace=False)
                         for i in idx]
            counts = np.array([len(p) for p in pos_lists])
            pos_rows = np.repeat(np.arange(b), counts)
            pos = np.concatenate(pos_lists).astype(np.int64)
            hard = np.concatenate([rng.choice(train.hard[i], size=cfg.n_hard,
                                              replace=len(train.hard[i]) < cfg.n_hard) for i in idx])
            cands = np.concatenate([pos, hard])
            mask = torch.from_numpy(ignore_mat[idx][:, cands])  # relevant -> never a negative

            e = Q_t[idx]
            e_in = e
            if cfg.input_noise > 0:
                e_in = F.normalize(e + cfg.input_noise * torch.randn_like(e) / math.sqrt(dim), dim=-1)
            q = model(e_in)
            docs = D_t[cands]
            if cfg.symmetric:
                docs = model(docs)
            logits = (q @ docs.T) / cfg.temperature
            lse_neg = torch.logsumexp(logits.masked_fill(mask, float("-inf")), dim=1)
            s_pos = logits[torch.from_numpy(pos_rows), torch.arange(len(pos))]
            # -log(e^s_pos / (e^s_pos + sum_neg e^s_neg)), averaged per query then over queries
            per_pair = F.softplus(lse_neg[torch.from_numpy(pos_rows)] - s_pos)
            weights = torch.from_numpy(1.0 / counts[pos_rows]).float()
            loss = (per_pair * weights).sum() / b
            if cfg.stay_close > 0:
                loss = loss + cfg.stay_close * (1 - (q * e).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        row = snapshot(epoch, float(np.mean(losses)))
        history.append(row)
        if verbose:
            print(f"    epoch {epoch:3d} loss {row['loss']:.4f} dev {row['dev_ndcg@10']:.4f}"
                  + (f" train {row['train_ndcg@10']:.4f}" if "train_ndcg@10" in row else ""))
        if cfg.fixed_epochs is None:
            if row["dev_ndcg@10"] > best_dev + 1e-5:
                best_dev, best_epoch, bad = row["dev_ndcg@10"], epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
    if cfg.fixed_epochs is None:
        model.load_state_dict(best_state)
    else:
        best_epoch, best_dev = epochs, history[-1]["dev_ndcg@10"]
    model.eval()
    return TrainResult(model, cfg, best_epoch, best_dev, history)
