"""Ranking metrics matching the BEIR / pytrec_eval conventions (linear gain nDCG, MAP divided
by the total number of relevant docs)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set

import numpy as np

METRICS = ("ndcg@10", "recall@10", "recall@100", "mrr@10", "map@100")


def rank_topk(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    s = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-s, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def apply_exclusions(scores: np.ndarray, exclude: Optional[Sequence[Set[int]]]) -> np.ndarray:
    if not exclude or not any(exclude):
        return scores
    scores = scores.copy()
    for i, ex in enumerate(exclude):
        if ex:
            scores[i, list(ex)] = -np.inf
    return scores


def evaluate(scores: np.ndarray, rels: List[Dict[int, int]],
             exclude: Optional[Sequence[Set[int]]] = None) -> Dict[str, np.ndarray]:
    """scores: (n_queries, n_docs). rels[i]: {doc_index: grade>0}. Returns per-query arrays."""
    assert scores.shape[0] == len(rels)
    scores = apply_exclusions(scores, exclude)
    top = rank_topk(scores, 100)
    n = len(rels)
    out = {m: np.zeros(n) for m in METRICS}
    disc = 1.0 / np.log2(np.arange(2, 102))
    for i, rel in enumerate(rels):
        if not rel:
            raise ValueError("query without relevant docs")
        grades = np.array([rel.get(int(d), 0) for d in top[i]], dtype=float)
        hits = grades > 0
        ideal = np.array(sorted(rel.values(), reverse=True)[:10], dtype=float)
        idcg = (ideal * disc[:len(ideal)]).sum()
        g10 = grades[:10]
        out["ndcg@10"][i] = (g10 * disc[:len(g10)]).sum() / idcg
        out["recall@10"][i] = hits[:10].sum() / len(rel)
        out["recall@100"][i] = hits[:100].sum() / len(rel)
        first = np.flatnonzero(hits[:10])
        out["mrr@10"][i] = 1.0 / (first[0] + 1) if len(first) else 0.0
        prec = np.cumsum(hits[:100]) / np.arange(1, len(hits[:100]) + 1)
        out["map@100"][i] = prec[hits[:100]].sum() / len(rel)
    return out


def mean_metrics(per_query: Dict[str, np.ndarray]) -> Dict[str, float]:
    return {k: float(np.mean(v)) for k, v in per_query.items()}
