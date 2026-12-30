"""Stdlib TF-IDF / cosine retrieval.

Simulates the vector-similarity step of a vector database without any
external embedding model. Crucially, an index is built *per query* from only
the documents the caller is permitted to see, so term statistics (IDF) never
leak information about restricted documents either.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .models import Document

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from how i in is it me of on or our "
    "tell the to us we what when where which who why with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class TfidfIndex:
    """TF-IDF index over a fixed (already access-filtered) document set."""

    def __init__(self, documents: list[Document]):
        self.documents = documents
        doc_tokens = [tokenize(f"{d.title} {d.title} {d.body}") for d in documents]
        n = len(documents)
        df: Counter[str] = Counter()
        for tokens in doc_tokens:
            df.update(set(tokens))
        # Smoothed IDF, always positive.
        self._idf = {
            term: math.log((1 + n) / (1 + count)) + 1.0
            for term, count in df.items()
        }
        self._vectors = [self._vectorize(tokens) for tokens in doc_tokens]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vec = {
            term: (count / len(tokens)) * self._idf.get(term, 0.0)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {term: v / norm for term, v in vec.items()}

    def search(self, query: str, top_k: int = 3) -> list[tuple[Document, float]]:
        """Return up to ``top_k`` (document, cosine score), best first."""
        qvec = self._vectorize(tokenize(query))
        if not qvec:
            return []
        scored = []
        for doc, dvec in zip(self.documents, self._vectors):
            score = sum(weight * dvec.get(term, 0.0) for term, weight in qvec.items())
            if score > 0:
                scored.append((doc, round(score, 4)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
