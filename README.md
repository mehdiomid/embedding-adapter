# Residual adapter on OpenAI embeddings: NFCorpus

Can a small residual adapter, trained on a laptop CPU, improve how well
`text-embedding-3-large` finds medical research papers for health questions written in everyday language?

**Result:** nDCG@10 rises from **0.4215 → 0.5108** (+21%, p ≈ 2×10⁻¹⁶) on the NFCorpus test set. The adapter
is the only addition: no BM25, reranker or query expansion. See
[results/openai-text-embedding-3-large/REPORT.md](results/openai-text-embedding-3-large/REPORT.md).

- **Task:** rank about 3,600 PubMed abstracts for questions from NutritionFacts.org
  (e.g. "Does eating red meat cause cancer?"). Data: NFCorpus from BEIR, official train/dev/test splits.
- **Model:** OpenAI embeddings are frozen and cached. The adapter is a learned residual map,
  e′ = normalize(e + f(e)), initialized to the exact identity.
- **Training:** multi-positive InfoNCE with in-batch and mined hard negatives (raw ranks 30–100, relevant docs
  masked), regularized with a stay-close penalty, input noise and weight decay.
- **Selection:** random search on dev → top configs re-scored by 5-fold cross-validation → test scored once.

## Two rounds

| | Folder | Scripts | What it is |
|---|---|---|---|
| **Final** | `results/<emb>/` | `05_train_final.py`, `06_report_final.py` | Architecture and regularization search, CV selection, 5-seed ensemble |
| v0 | `results/<emb>/v0/` | `03_run_v0.py`, `04_report_v0.py` | First attempt: one pre-registered query-only residual adapter plus variants |

Both rounds report the same checks:

| | |
|---|---|
| Metrics | nDCG@10, Recall@10/100, MRR@10, MAP@100; paired bootstrap CIs + Wilcoxon; 5 seeds |
| Where it helps | gain by query↔paper word overlap and by query length; per-query wins/losses |
| Data efficiency | 10 / 25 / 50 / 100 % of training queries |
| Out-of-domain | NFCorpus adapter applied to SciFact |
| Negative controls | shuffled labels; rhyme retrieval ("information not there") |
| Leakage | near-duplicate test queries vs train, with filtered results |

v0 also has BM25, shorter vectors (256/1024 dims) and a stay-close sweep.

## Run it

```bash
cd ~/projects/embedding-adapter
cp .env.example .env            # add your OpenAI key
.venv/bin/python scripts/01_download_data.py
.venv/bin/python scripts/02_embed.py --backend openai          # prints token/cost estimate
.venv/bin/python scripts/02_embed.py --backend openai --yes    # embeds and caches once (~$0.35)

# 1) v0, the first attempt (~1–2 h on CPU)
.venv/bin/python scripts/03_run_v0.py
.venv/bin/python scripts/04_report_v0.py results/openai-text-embedding-3-large/v0

# 2) final model (~3–4 h on CPU, resumable); its report compares against v0
.venv/bin/python scripts/05_train_final.py
.venv/bin/python scripts/06_report_final.py results/openai-text-embedding-3-large

# 3) baseline comparison with other OpenAI models (NFCorpus only, a few cents)
.venv/bin/python scripts/02_embed.py --model text-embedding-ada-002 --only nfcorpus --yes
.venv/bin/python scripts/02_embed.py --model text-embedding-3-small --only nfcorpus --yes
.venv/bin/python scripts/07_compare_models.py      # -> results/model_comparison.md
```

A free, fast smoke test of the whole pipeline uses hashed bag-of-words vectors:

```bash
.venv/bin/python scripts/02_embed.py --backend fake
.venv/bin/python scripts/03_run_v0.py --emb fake --quick
.venv/bin/python scripts/04_report_v0.py results/dummy_test/v0
.venv/bin/python scripts/05_train_final.py --emb fake --quick
.venv/bin/python scripts/06_report_final.py results/dummy_test
.venv/bin/python -m pytest -q tests
```

## Layout

```
adapterlab/   data loading, embedding cache, metrics, adapters, trainer, BM25, stats, rhyme task, analysis
scripts/      01 download · 02 embed · 03–04 v0 run + report · 05–06 final run + report · 07 model comparison
tests/        metric hand-checks, identity-at-init, blend, multi-positive training, rhyme keys, stats
results/<emb>/        final REPORT.md, results.json, figures/, models/, run.log
results/<emb>/v0/     first attempt: same structure
```

## Notes

- Environment: Python 3.9 venv with torch 2.2.2 (the last Intel-Mac build; it needs `numpy<2`).
- The NFCorpus train qrels in BEIR are all grade 1, so training doesn't weight by grade. Dev/test are graded (1, 2).
- Every paper relevant to a test query also appears as a positive for some training query, so these results
  don't yet show generalization to unseen papers.
- Research benchmark only; not validated for clinical use.
