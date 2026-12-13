"""Paired significance testing over per-query scores."""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_compare(base: np.ndarray, new: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    d = np.asarray(new) - np.asarray(base)
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    nonzero = d[np.abs(d) > 1e-12]
    p = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) > 10 else float("nan")
    rel = float(d.mean() / np.mean(base)) if np.mean(base) > 0 else float("nan")
    return {
        "base_mean": float(np.mean(base)), "new_mean": float(np.mean(new)),
        "delta": float(d.mean()), "relative_delta": rel,
        "ci95": [float(lo), float(hi)], "wilcoxon_p": p,
        "wins": int((d > 1e-12).sum()), "ties": int((np.abs(d) <= 1e-12).sum()),
        "losses": int((d < -1e-12).sum()), "n": int(len(d)),
    }
