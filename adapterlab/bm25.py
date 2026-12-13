"""BM25 keyword-search reference baseline."""
from __future__ import annotations

import re
from typing import List

import numpy as np
from rank_bm25 import BM25Okapi

STOPWORDS = set("""a an and are as at be but by for from has have how i if in into is it its
of on or our s should so than that the their them then there these they this to was we were
what when where which who why will with you your can do does vs""".split())


def tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, doc_texts: List[str]):
        self.bm25 = BM25Okapi([tokenize(t) for t in doc_texts])

    def scores(self, queries: List[str]) -> np.ndarray:
        return np.stack([self.bm25.get_scores(tokenize(q)) for q in queries]).astype(np.float32)
