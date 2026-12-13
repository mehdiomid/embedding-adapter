"""Raw retrieval quality of several OpenAI embedding models on the NFCorpus test split,
next to the final adapter on text-embedding-3-large.

Embed the other models first (NFCorpus only, a few cents):
  python scripts/02_embed.py --model text-embedding-ada-002 --only nfcorpus --yes
  python scripts/02_embed.py --model text-embedding-3-small --only nfcorpus --yes
then:
  python scripts/07_compare_models.py

Writes results/model_comparison.{json,md} and results/figures/model_comparison.png.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapterlab.data import load_beir  # noqa: E402
from adapterlab.embed import l2_normalize, load_embeddings  # noqa: E402
from adapterlab.metrics import evaluate, mean_metrics  # noqa: E402
from adapterlab.paths import EMB_ROOT, RESULTS_ROOT  # noqa: E402

MODELS = [  # (folder model name, label, release)
    ("text-embedding-ada-002", "ada-002", "Dec 2022"),
    ("text-embedding-3-small", "3-small", "Jan 2024"),
    ("text-embedding-3-large", "3-large", "Jan 2024"),
]
FINAL = "openai-text-embedding-3-large"


def main():
    nf = load_beir("nfcorpus")
    te_qids = nf.split_queries("test")
    rels = [nf.rel_indices("test", q) for q in te_qids]
    rows = []
    for model, label, release in MODELS:
        emb = EMB_ROOT / f"openai-{model}"
        if not (emb / "nfcorpus_corpus.npz").exists():
            print(f"skip {model}: not embedded (see docstring)")
            continue
        ids, D, _ = load_embeddings(emb / "nfcorpus_corpus.npz")
        assert ids == nf.doc_ids, model
        q_ids, Q, _ = load_embeddings(emb / "nfcorpus_queries.npz")
        qpos = {q: i for i, q in enumerate(q_ids)}
        D, Q = l2_normalize(D), l2_normalize(Q[[qpos[q] for q in te_qids]])
        m = mean_metrics(evaluate(Q @ D.T, rels))
        rows.append({"system": f"{label} (raw)", "model": model, "release": release, "dims": int(D.shape[1]), **m})
        print(f"{label:10s} dims={D.shape[1]:5d} " + " ".join(f"{k}={v:.4f}" for k, v in m.items()))

    final_path = RESULTS_ROOT / FINAL / "results.json"
    if final_path.exists():
        R = json.loads(final_path.read_text())
        ens = {k: v["new_mean"] for k, v in R["final"]["ensemble_vs_raw"].items()}
        raw = R["raw_test"]
        own = next((r for r in rows if r["model"] == "text-embedding-3-large"), None)
        if own is not None:  # same vectors, same split -> must reproduce the stored raw score
            assert abs(own["ndcg@10"] - raw["ndcg@10"]) < 1e-6, (own["ndcg@10"], raw["ndcg@10"])
        rows.append({"system": "3-large + adapter (final)", "model": "text-embedding-3-large",
                     "release": "this work", "dims": rows[-1]["dims"] if rows else 3072, **ens})

    out = RESULTS_ROOT / "model_comparison.json"
    out.write_text(json.dumps({"split": "nfcorpus test", "n_queries": len(te_qids), "rows": rows}, indent=1))

    metrics = ["ndcg@10", "recall@10", "recall@100", "mrr@10", "map@100"]
    L = ["# OpenAI embedding models on NFCorpus (test, raw cosine retrieval)\n",
         f"{len(te_qids)} test queries, {len(nf.doc_ids)} abstracts. Same split and metrics as the main report.\n",
         "| System | Dims | " + " | ".join(metrics) + " |", "|---|---|" + "---|" * len(metrics)]
    for r in rows:
        b = "**" if "adapter" in r["system"] else ""
        L.append(f"| {b}{r['system']}{b} | {r['dims']} | " + " | ".join(f"{b}{r[m]:.4f}{b}" for m in metrics) + " |")
    (RESULTS_ROOT / "model_comparison.md").write_text("\n".join(L) + "\n")

    figs = RESULTS_ROOT / "figures"
    figs.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    names = [r["system"].replace(" (raw)", "").replace(" + adapter (final)", "\n+ adapter") for r in rows]
    vals = [r["ndcg@10"] for r in rows]
    colors = ["#2f6fdf" if "adapter" in r["system"] else "#7a8599" for r in rows]
    ax.bar(names, vals, color=colors, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.006, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_ylabel("nDCG@10 (NFCorpus test)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figs / "model_comparison.png", dpi=150)
    print(f"wrote {out}, model_comparison.md, figures/model_comparison.png")


if __name__ == "__main__":
    main()
