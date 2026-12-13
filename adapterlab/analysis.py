"""Breakdowns of where the adapter helps, plus qualitative before/after examples."""
from __future__ import annotations

import re
from typing import Dict, List

import numpy as np

from .bm25 import STOPWORDS
from .metrics import rank_topk


def content_tokens(text: str) -> set:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {t[:-1] if len(t) > 4 and t.endswith("s") else t
            for t in toks if t not in STOPWORDS and len(t) > 2}


def lexical_overlap(query: str, rel_docs: List[str]) -> float:
    """Mean over relevant docs of the fraction of query content words that appear in the doc."""
    q = content_tokens(query)
    if not q:
        return float("nan")
    return float(np.mean([len(q & content_tokens(d)) / len(q) for d in rel_docs]))


def bucket_deltas(values: np.ndarray, base: np.ndarray, new: np.ndarray, edges: List[float],
                  labels: List[str]) -> List[dict]:
    out = []
    for lab, lo, hi in zip(labels, edges[:-1], edges[1:]):
        m = (values >= lo) & (values < hi)
        if m.sum() == 0:
            continue
        out.append({"bucket": lab, "n": int(m.sum()), "raw": float(base[m].mean()),
                    "adapter": float(new[m].mean()), "delta": float((new[m] - base[m]).mean()),
                    "win_rate": float(((new[m] - base[m]) > 1e-12).mean()),
                    "loss_rate": float(((new[m] - base[m]) < -1e-12).mean())})
    return out


def examples(qids: List[str], queries: Dict[str, str], rels: List[Dict[int, int]],
             raw_scores: np.ndarray, new_scores: np.ndarray, base_ndcg: np.ndarray,
             new_ndcg: np.ndarray, titles: List[str], picks: List[int], k: int = 5) -> List[dict]:
    raw_top = rank_topk(raw_scores[picks], k)
    new_top = rank_topk(new_scores[picks], k)
    out = []
    for j, i in enumerate(picks):
        def fmt(top):
            return [{"title": titles[d], "grade": int(rels[i].get(int(d), 0))} for d in top]
        out.append({"qid": qids[i], "query": queries[qids[i]], "n_relevant": len(rels[i]),
                    "raw_ndcg@10": float(base_ndcg[i]), "adapter_ndcg@10": float(new_ndcg[i]),
                    "raw_top": fmt(raw_top[j]), "adapter_top": fmt(new_top[j])})
    return out
