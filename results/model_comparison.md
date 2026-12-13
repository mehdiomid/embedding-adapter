# OpenAI embedding models on NFCorpus (test, raw cosine retrieval)

323 test queries, 3633 abstracts. Same split and metrics as the main report.

| System | Dims | ndcg@10 | recall@10 | recall@100 | mrr@10 | map@100 |
|---|---|---|---|---|---|---|
| ada-002 (raw) | 1536 | 0.3717 | 0.1842 | 0.3515 | 0.5769 | 0.1822 |
| 3-small (raw) | 1536 | 0.3854 | 0.1842 | 0.3619 | 0.5951 | 0.1872 |
| 3-large (raw) | 3072 | 0.4215 | 0.2122 | 0.3907 | 0.6270 | 0.2090 |
| **3-large + adapter (final)** | 3072 | **0.5108** | **0.2754** | **0.5408** | **0.6767** | **0.3109** |
