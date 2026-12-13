"""'Information not there' negative control: retrieve words that rhyme but are spelled differently.

Semantic embeddings encode meaning, not pronunciation, so a small adapter on top of them should
not be able to learn rhyme in a way that generalizes to unseen rhyme groups. It may still
memorize the training groups, which shows the adapter *can* fit, but the information it would
need to generalize isn't in the vectors.

Design choices that close shortcuts:
  * positives must differ in their last two letters ("through" / "blue"), so spelling overlap
    can't be used; same-spelling rhymes ("blue" / "glue") are excluded from ranking entirely
  * train / dev / test splits are by rhyme group, so test rhyme sounds are never seen in training
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np

from .paths import CMUDICT_PATH


def load_cmudict(path=CMUDICT_PATH) -> Dict[str, List[str]]:
    pron = {}
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if not line:
                continue
            word, *phones = line.split()
            if "(" in word:  # alternate pronunciations: keep the first
                continue
            pron[word] = phones
    return pron


def rhyme_key(phones: List[str]) -> Tuple[str, ...]:
    vowels = [i for i, p in enumerate(phones) if p[-1].isdigit()]
    if not vowels:
        return tuple()
    stressed = [i for i in vowels if phones[i].endswith("1")]
    start = stressed[-1] if stressed else vowels[-1]
    return tuple(re.sub(r"\d", "", p) for p in phones[start:])


def build_vocab(texts: List[str], pron: Dict[str, List[str]], max_words: int = 6000,
                min_count: int = 3) -> List[str]:
    counts = Counter(t for text in texts for t in re.findall(r"[a-z]+", text.lower())
                     if 3 <= len(t) <= 12)
    words = [w for w, c in counts.most_common() if c >= min_count and w in pron]
    return sorted(words[:max_words])


def build_rhyme_task(words: List[str], pron: Dict[str, List[str]], seed: int = 0,
                     fractions=(0.7, 0.15, 0.15)) -> dict:
    index = {w: i for i, w in enumerate(words)}
    keys = {w: rhyme_key(pron[w]) for w in words}
    groups = defaultdict(list)
    for w, k in keys.items():
        if k:
            groups[k].append(w)
    entries = {}  # word -> (positives, ignore)
    for w in words:
        k = keys[w]
        if not k:
            continue
        rhymes = [r for r in groups[k] if r != w]
        pos = [r for r in rhymes if r[-2:] != w[-2:]]
        if pos:
            entries[w] = ([index[r] for r in pos], {index[r] for r in rhymes} | {index[w]})
    qkeys = sorted({keys[w] for w in entries})
    rng = np.random.default_rng(seed)
    rng.shuffle(qkeys)
    n_tr = int(len(qkeys) * fractions[0])
    n_dev = int(len(qkeys) * fractions[1])
    split_of = {k: ("train" if i < n_tr else "dev" if i < n_tr + n_dev else "test")
                for i, k in enumerate(qkeys)}
    splits = {"train": [], "dev": [], "test": []}
    for w, (pos, ignore) in sorted(entries.items()):
        splits[split_of[keys[w]]].append({"word": w, "query_index": index[w],
                                          "pos": pos, "ignore": ignore})
    return {"words": words, "splits": splits,
            "n_groups": {s: sum(1 for k in qkeys if split_of[k] == s) for s in splits}}
