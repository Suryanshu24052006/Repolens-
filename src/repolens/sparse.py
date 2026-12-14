"""BM25 over code tokens (ported from finseek) and reciprocal rank fusion."""
from __future__ import annotations

import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

Ranking = list[tuple[str, float]]

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def code_tokens(text: str) -> list[str]:
    """Identifiers split on snake_case and camelCase; a multi-part identifier is also kept whole."""
    out: list[str] = []
    for ident in _IDENT.findall(text):
        parts = [p.lower() for piece in ident.split("_") for p in _CAMEL.findall(piece)]
        if len(parts) > 1:
            out.append(ident.lower())
        out.extend(parts or [ident.lower()])
    return out


class BM25:
    """Okapi BM25: score(q, d) = sum over query terms of idf * tf (k1 + 1) / (tf + k1 (1 - b + b |d| / avgdl))."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.vec = CountVectorizer(analyzer=code_tokens)

    def fit(self, doc_ids: list[str], docs: list[str]) -> "BM25":
        self.doc_ids = list(doc_ids)
        tf = self.vec.fit_transform(docs).tocsr().astype(np.float32)
        n = tf.shape[0]
        dl = np.asarray(tf.sum(1)).ravel()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = self.k1 * (1 - self.b + self.b * dl / max(dl.mean(), 1e-9))
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        data = tf.data * (self.k1 + 1) / (tf.data + norm[rows]) * idf[tf.indices]
        self.weights = sparse.csr_matrix((data, tf.indices, tf.indptr), shape=tf.shape).T.tocsr()
        return self

    def search(self, query: str, k: int = 50) -> Ranking:
        q = self.vec.transform([query])
        q.data[:] = 1.0  # each distinct query term counts once
        scores = (q @ self.weights).toarray().ravel()
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.doc_ids[j], float(scores[j])) for j in top if scores[j] > 0]


def rrf(rankings: list[Ranking], k: int = 60, top: int = 50) -> Ranking:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank of d)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for r, (d, _) in enumerate(ranking):
            scores[d] = scores.get(d, 0.0) + 1.0 / (k + r + 1)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
