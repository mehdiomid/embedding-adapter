"""Embed every text the experiments need, once, and cache it.

  python scripts/02_embed.py --backend openai          # prints estimate, asks for --yes
  python scripts/02_embed.py --backend openai --yes
  python scripts/02_embed.py --backend fake            # local smoke-test vectors, free
  python scripts/02_embed.py --model text-embedding-3-small --only nfcorpus --yes   # baseline comparison
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv  # noqa: E402

from adapterlab.data import load_beir  # noqa: E402
from adapterlab.embed import DEFAULT_MODEL, embed_and_cache, estimate_tokens  # noqa: E402
from adapterlab.paths import EMB_ROOT, ROOT  # noqa: E402
from adapterlab.rhyme import build_vocab, load_cmudict  # noqa: E402

PRICE_PER_M = {"text-embedding-3-large": 0.13, "text-embedding-3-small": 0.02,
               "text-embedding-ada-002": 0.10}  # USD per 1M tokens at time of writing; verify


def emb_dir(backend: str, model: str) -> Path:
    return EMB_ROOT / ("fake" if backend == "fake" else f"openai-{model}")


def jobs(only=None):
    nf = load_beir("nfcorpus")
    sf = load_beir("scifact")
    nf_q = sorted(nf.queries)
    sf_q = sf.split_queries("test")
    words = build_vocab([nf.doc_text(i) for i in range(len(nf.doc_ids))], load_cmudict())
    return [
        ("nfcorpus_corpus", nf.doc_ids, [nf.doc_text(i) for i in range(len(nf.doc_ids))]),
        ("nfcorpus_queries", nf_q, [nf.queries[q] for q in nf_q]),
        ("scifact_corpus", sf.doc_ids, [sf.doc_text(i) for i in range(len(sf.doc_ids))]),
        ("scifact_queries", sf_q, [sf.queries[q] for q in sf_q]),
        ("rhyme_words", words, words),
    ] if only is None else [
        ("nfcorpus_corpus", nf.doc_ids, [nf.doc_text(i) for i in range(len(nf.doc_ids))]),
        ("nfcorpus_queries", nf_q, [nf.queries[q] for q in nf_q]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["openai", "fake"], default="openai")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--yes", action="store_true", help="confirm the OpenAI spend")
    ap.add_argument("--only", choices=["nfcorpus"], default=None,
                    help="embed only the NFCorpus corpus + queries (for baseline model comparisons)")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")

    todo = jobs(args.only)
    if args.backend == "openai":
        tokens = sum(estimate_tokens(t) for _, _, t in todo)
        price = PRICE_PER_M.get(args.model)
        cost = f"~${tokens / 1e6 * price:.2f}" if price else "unknown cost"
        print(f"Model {args.model}: ~{tokens / 1e6:.2f}M tokens, {cost} (estimate; check current pricing)")
        if not os.environ.get("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is not set. Put it in .env (see .env.example) or export it.")
        if not args.yes:
            sys.exit("Re-run with --yes to proceed.")

    out = emb_dir(args.backend, args.model)
    print(f"Writing to {out}")
    for name, ids, texts in todo:
        embed_and_cache(out / f"{name}.npz", ids, texts, args.backend, args.model)
    print("done")


if __name__ == "__main__":
    main()
