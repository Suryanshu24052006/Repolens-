"""Dense search: dot product over normalised embeddings (no vector database needed at repo scale)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .sparse import Ranking


class DenseIndex:
    def __init__(self, encoder, query_prefix: str = "", batch_size: int = 64):
        self.encoder, self.query_prefix, self.batch_size = encoder, query_prefix, batch_size

    def _encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.encoder.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                              convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)

    def fit(self, doc_ids: list[str], docs: list[str]) -> "DenseIndex":
        self.doc_ids = list(doc_ids)
        self.emb = self._encode(docs)
        return self

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "emb.npy", self.emb.astype(np.float16))
        (folder / "ids.json").write_text(json.dumps(self.doc_ids))

    def load(self, folder: str | Path) -> "DenseIndex":
        folder = Path(folder)
        self.emb = np.load(folder / "emb.npy").astype(np.float32)
        self.doc_ids = json.loads((folder / "ids.json").read_text())
        return self

    def search(self, query: str, k: int = 50) -> Ranking:
        scores = self.emb @ self._encode([self.query_prefix + query])[0]
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.doc_ids[j], float(scores[j])) for j in top]
