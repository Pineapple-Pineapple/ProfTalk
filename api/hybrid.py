"""Hybrid retrieval: BM25 keyword search fused with the dense (embedding) search.

Dense embeddings capture meaning ("tough marker" ~ "harsh grader") but are weak on rare exact strings:
professor surnames, course codes, a phrase quoted from a review. BM25 is the opposite. Reciprocal Rank
Fusion (Cormack et al., 2009) combines the two ranked lists without having to calibrate their scores:

    score(doc) = sum over retrievers of 1 / (RRF_K + rank of doc in that retriever)

`HybridStore` is a drop-in wrapper around the existing langchain Chroma store: same
`similarity_search(query, k, filter)` signature and the same metadata-filter syntax, and every other
attribute is forwarded to the wrapped store.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np
from langchain_core.documents import Document

RRF_K = 60
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25Index:
    """Okapi BM25 over a fixed corpus, scored with NumPy (a few ms per query for ~20k documents)."""

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(texts)
        lengths = np.zeros(self.n, dtype=np.float32)
        postings: dict[str, dict[int, int]] = defaultdict(dict)
        for i, t in enumerate(texts):
            toks = tokenize(t)
            lengths[i] = len(toks)
            for tok in toks:
                postings[tok][i] = postings[tok].get(i, 0) + 1
        self.avgdl = float(lengths.mean()) if self.n else 0.0
        self.norm = (k1 * (1 - b + b * lengths / max(self.avgdl, 1e-9))).astype(np.float32)
        self.postings = {
            tok: (np.fromiter(d.keys(), dtype=np.int64), np.fromiter(d.values(), dtype=np.float32))
            for tok, d in postings.items()
        }
        self.idf = {tok: math.log(1 + (self.n - len(ix) + 0.5) / (len(ix) + 0.5))
                    for tok, (ix, _) in self.postings.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for tok in set(tokenize(query)):
            if tok not in self.postings:
                continue
            ix, tf = self.postings[tok]
            s[ix] += self.idf[tok] * tf * (self.k1 + 1) / (tf + self.norm[ix])
        return s


def matches(meta: dict, flt: dict | None) -> bool:
    """Evaluate a Chroma-style metadata filter ($eq, $ne, $in, $nin, $and, $or, plain equality)."""
    if not flt:
        return True
    for key, cond in flt.items():
        if key == "$and":
            if not all(matches(meta, c) for c in cond):
                return False
        elif key == "$or":
            if not any(matches(meta, c) for c in cond):
                return False
        elif isinstance(cond, dict):
            v = meta.get(key)
            for op, target in cond.items():
                ok = {"$eq": v == target, "$ne": v != target,
                      "$in": v in target if op == "$in" else None,
                      "$nin": v not in target if op == "$nin" else None}.get(op)
                if ok is None:
                    raise ValueError(f"unsupported filter operator {op}")
                if not ok:
                    return False
        elif meta.get(key) != cond:
            return False
    return True


def rrf_fuse(rankings: list[list[str]], k: int, rrf_k: int = RRF_K) -> list[str]:
    score: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            score[doc_id] += 1.0 / (rrf_k + rank + 1)
    return sorted(score, key=lambda d: -score[d])[:k]


class HybridStore:
    def __init__(self, dense_store, fetch_k: int = 50):
        self._dense = dense_store
        self.fetch_k = fetch_k
        got = dense_store._collection.get(include=["documents", "metadatas"])
        self._ids = got["ids"]
        self._texts = got["documents"]
        self._metas = got["metadatas"]
        self._index = {i: n for n, i in enumerate(self._ids)}
        self.bm25 = BM25Index(self._texts)
        self._filter_cache: dict[str, np.ndarray] = {}

    def __getattr__(self, name):  # forward everything else (e.g. _collection) to the dense store
        return getattr(self._dense, name)

    def _mask(self, flt: dict | None) -> np.ndarray | None:
        if not flt:
            return None
        key = repr(flt)
        if key not in self._filter_cache:
            if len(self._filter_cache) > 512:
                self._filter_cache.clear()
            self._filter_cache[key] = np.array([matches(m, flt) for m in self._metas], dtype=bool)
        return self._filter_cache[key]

    def bm25_search_ids(self, query: str, k: int, filter: dict | None = None) -> list[str]:
        s = self.bm25.scores(query)
        mask = self._mask(filter)
        if mask is not None:
            s = np.where(mask, s, -1.0)
        k = min(k, len(s))
        top = np.argpartition(-s, k - 1)[:k] if k < len(s) else np.arange(len(s))
        top = top[np.argsort(-s[top])]
        return [self._ids[i] for i in top if s[i] > 0]

    def _doc(self, doc_id: str) -> Document:
        n = self._index[doc_id]
        return Document(page_content=self._texts[n], metadata=self._metas[n])

    def dense_search_ids(self, query: str, k: int, filter: dict | None = None) -> list[str]:
        docs = self._dense.similarity_search(query, k=k, filter=filter)
        return [d.metadata.get("doc_id") or d.id for d in docs]

    def similarity_search(self, query: str, k: int = 4, filter: dict | None = None, **kwargs) -> list[Document]:
        fetch = max(self.fetch_k, 2 * k)
        dense = [i for i in self.dense_search_ids(query, fetch, filter) if i in self._index]
        sparse = self.bm25_search_ids(query, fetch, filter)
        return [self._doc(i) for i in rrf_fuse([dense, sparse], k)]
