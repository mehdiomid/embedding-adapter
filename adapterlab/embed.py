"""Embedding with OpenAI (cached to disk) plus a fake local backend for pipeline smoke tests."""
from __future__ import annotations

import datetime as dt
import json
import re
import time
import zlib
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

DEFAULT_MODEL = "text-embedding-3-large"


def save_embeddings(path: Path, ids: Sequence[str], X: np.ndarray, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array(list(ids), dtype=str), X=X.astype(np.float32), meta=json.dumps(meta))


def load_embeddings(path: Path) -> Tuple[List[str], np.ndarray, dict]:
    z = np.load(path, allow_pickle=False)
    return [str(x) for x in z["ids"]], z["X"].astype(np.float32), json.loads(str(z["meta"]))


def l2_normalize(X: np.ndarray) -> np.ndarray:
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)


def truncate_dims(X: np.ndarray, dims: int) -> np.ndarray:
    """text-embedding-3 models are trained so that a prefix of the vector, re-normalized,
    is a valid shorter embedding (equivalent to the API's `dimensions` parameter)."""
    return l2_normalize(X[:, :dims])


# ---------------------------------------------------------------- OpenAI backend
def embed_openai(texts: List[str], model: str, batch_size: int = 96,
                 partial_path: Path | None = None) -> np.ndarray:
    from openai import OpenAI

    client = OpenAI(max_retries=8)
    done: List[np.ndarray] = []
    if partial_path is not None and partial_path.exists():
        done = list(np.load(partial_path)["X"])
        print(f"  resuming from {len(done)} cached vectors")
    for start in range(len(done), len(texts), batch_size):
        batch = texts[start:start + batch_size]
        for attempt in range(5):
            try:
                resp = client.embeddings.create(model=model, input=batch)
                break
            except Exception as e:  # network hiccups beyond the client's own retries
                if attempt == 4:
                    raise
                wait = 2 ** attempt * 5
                print(f"  error {type(e).__name__}: {e}; retrying in {wait}s")
                time.sleep(wait)
        vecs = [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
        done.extend(np.asarray(v, dtype=np.float32) for v in vecs)
        if partial_path is not None and (start // batch_size) % 10 == 0:
            np.savez(partial_path, X=np.stack(done))
        print(f"  {len(done)}/{len(texts)}", end="\r", flush=True)
    print()
    if partial_path is not None and partial_path.exists():
        partial_path.unlink()
    return np.stack(done)


# ---------------------------------------------------------------- fake backend
def embed_fake(texts: List[str], dim: int = 768) -> np.ndarray:
    """Deterministic hashed bag-of-words vectors. Only for testing the pipeline end to end:
    it has no semantics beyond exact word overlap."""
    cache = {}

    def tok_vec(tok: str) -> np.ndarray:
        if tok not in cache:
            rng = np.random.default_rng(zlib.crc32(tok.encode()))
            cache[tok] = rng.standard_normal(dim).astype(np.float32)
        return cache[tok]

    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        toks = re.findall(r"[a-z0-9]+", t.lower()) or ["empty"]
        for tok in toks:
            out[i] += tok_vec(tok)
    return l2_normalize(out)


def embed_and_cache(path: Path, ids: Sequence[str], texts: List[str], backend: str,
                    model: str = DEFAULT_MODEL) -> None:
    if path.exists():
        cached_ids, _, _ = load_embeddings(path)
        if cached_ids == list(ids):
            print(f"  cached: {path.name} ({len(ids)} vectors)")
            return
        print(f"  cache mismatch for {path.name}; re-embedding")
    print(f"  embedding {len(texts)} texts -> {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if backend == "openai":
        X = embed_openai(texts, model, partial_path=path.with_suffix(".partial.npz"))
        meta = {"backend": "openai", "model": model}
    elif backend == "fake":
        X = embed_fake(texts)
        meta = {"backend": "fake", "model": "hashed-bow-768"}
    else:
        raise ValueError(backend)
    meta.update({"dims": int(X.shape[1]), "count": len(ids),
                 "created": dt.datetime.now().isoformat(timespec="seconds")})
    save_embeddings(path, ids, X, meta)


def estimate_tokens(texts: List[str]) -> int:
    """Rough estimate (~1.35 tokens per whitespace word for English/biomedical text)."""
    return int(sum(len(t.split()) for t in texts) * 1.35)
