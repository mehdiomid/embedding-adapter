"""Loading BEIR-format datasets (corpus.jsonl, queries.jsonl, qrels/*.tsv)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List

from .paths import RAW


@dataclass
class BeirDataset:
    name: str
    doc_ids: List[str]
    doc_titles: List[str]
    doc_bodies: List[str]
    queries: Dict[str, str]  # qid -> text
    qrels: Dict[str, Dict[str, Dict[str, int]]]  # split -> qid -> doc_id -> grade (>0 only)
    doc_index: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.doc_index = {d: i for i, d in enumerate(self.doc_ids)}

    def doc_text(self, i: int) -> str:
        title, body = self.doc_titles[i].strip(), self.doc_bodies[i].strip()
        text = f"{title}. {body}" if title and body else (title or body)
        return " ".join(text.split()) or "untitled"

    def split_queries(self, split: str) -> List[str]:
        """Query ids in a split that have at least one relevant doc present in the corpus."""
        out = []
        for qid, rels in self.qrels[split].items():
            if qid in self.queries and any(d in self.doc_index for d in rels):
                out.append(qid)
        return sorted(out)

    def rel_indices(self, split: str, qid: str) -> Dict[int, int]:
        """Relevant docs as {doc_index: grade}."""
        return {self.doc_index[d]: g for d, g in self.qrels[split][qid].items() if d in self.doc_index}


def load_beir(name: str) -> BeirDataset:
    root = RAW / name
    doc_ids, titles, bodies = [], [], []
    with open(root / "corpus.jsonl") as f:
        for line in f:
            d = json.loads(line)
            doc_ids.append(d["_id"])
            titles.append(d.get("title") or "")
            bodies.append(d.get("text") or "")
    queries = {}
    with open(root / "queries.jsonl") as f:
        for line in f:
            d = json.loads(line)
            queries[d["_id"]] = d["text"]
    qrels: Dict[str, Dict[str, Dict[str, int]]] = {}
    for path in sorted((root / "qrels").glob("*.tsv")):
        split = path.stem
        qrels[split] = {}
        with open(path) as f:
            next(f)  # header
            for line in f:
                qid, did, grade = line.rstrip("\n").split("\t")
                if int(grade) > 0:
                    qrels[split].setdefault(qid, {})[did] = int(grade)
    return BeirDataset(name, doc_ids, titles, bodies, queries, qrels)
