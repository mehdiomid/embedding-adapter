import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapterlab.metrics import evaluate  # noqa: E402
from adapterlab.models import build_adapter  # noqa: E402
from adapterlab.rhyme import rhyme_key  # noqa: E402
from adapterlab.stats import paired_compare  # noqa: E402


def test_metrics_hand_computed():
    # one query, 5 docs, ranking by score: d0, d1, d2, d3, d4
    scores = np.array([[0.9, 0.8, 0.7, 0.6, 0.5]])
    rels = [{1: 2, 3: 1}]  # d1 grade 2 at rank 2, d3 grade 1 at rank 4
    m = evaluate(scores, rels)
    dcg = 2 / np.log2(3) + 1 / np.log2(5)
    idcg = 2 / np.log2(2) + 1 / np.log2(3)
    assert np.isclose(m["ndcg@10"][0], dcg / idcg)
    assert np.isclose(m["recall@10"][0], 1.0)
    assert np.isclose(m["mrr@10"][0], 0.5)
    assert np.isclose(m["map@100"][0], (1 / 2 + 2 / 4) / 2)


def test_exclusions_remove_docs_from_ranking():
    scores = np.array([[0.9, 0.8, 0.7]])
    m = evaluate(scores, [{1: 1}], exclude=[{0}])
    assert np.isclose(m["mrr@10"][0], 1.0)


def test_adapters_start_as_identity():
    e = torch.nn.functional.normalize(torch.randn(8, 64), dim=-1)
    for kind in ("residual", "linear_residual", "full_linear"):
        model = build_adapter(kind, 64, 16, 0.1).eval()
        assert torch.allclose(model(e), e, atol=1e-6), kind


def test_rhyme_key():
    assert rhyme_key("TH R UW1".split()) == rhyme_key("B L UW1".split()) == ("UW",)
    assert rhyme_key("N UW0 T R IH1 SH AH0 N".split()) == ("IH", "SH", "AH", "N")


def test_paired_compare_detects_improvement():
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 1, 200)
    new = base + 0.05 + rng.normal(0, 0.02, 200)
    r = paired_compare(base, new)
    assert r["ci95"][0] > 0 and r["wilcoxon_p"] < 1e-6 and r["wins"] > 180


def test_blend_endpoints():
    from adapterlab.train import blend
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(5, 16)); raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    ad = rng.normal(size=(5, 16)); ad /= np.linalg.norm(ad, axis=1, keepdims=True)
    assert np.allclose(blend(ad, raw, 0.0), raw) and np.allclose(blend(ad, raw, 1.0), ad)


def test_multi_positive_training_learns_a_rotation():
    """Queries are rotated copies of their target docs; the adapter must learn to undo it."""
    from adapterlab.train import EvalData, TrainConfig, TrainData, mine_hard_negatives, train_adapter
    rng = np.random.default_rng(0)
    d, n_docs = 32, 300
    D = rng.normal(size=(n_docs, d)).astype(np.float32); D /= np.linalg.norm(D, axis=1, keepdims=True)
    Rm, _ = np.linalg.qr(rng.normal(size=(d, d)))
    groups = [rng.choice(n_docs, 3, replace=False) for _ in range(400)]
    Q = np.stack([D[g].mean(0) @ Rm for g in groups]).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    tr = mine_hard_negatives(TrainData(Q[:300], [np.array(g) for g in groups[:300]],
                                       [set(g.tolist()) for g in groups[:300]]), D, lo=5, hi=40)
    dev = EvalData(Q[300:], [{int(x): 1 for x in g} for g in groups[300:]])
    res = train_adapter(D, tr, dev, TrainConfig(kind="full_linear", lr=3e-3, n_pos=3, batch_size=64,
                                                temperature=0.05, max_epochs=40, patience=40))
    assert res.history[0]["dev_ndcg@10"] < 0.3 and res.best_dev > 0.8, (res.history[0], res.best_dev)
