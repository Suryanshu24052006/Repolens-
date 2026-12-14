"""RepoIndex: chunks + graph + BM25 (+ optional dense index) for one repo, with save/load."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .chunking import Chunk, chunk_repo
from .dense import DenseIndex
from .graph import CodeGraph
from .sparse import BM25, rrf

MODES = ("bm25", "dense", "hybrid", "hybrid+graph")
GRAPH_RELATIONS = ("calls", "called_by", "imports")
MAX_READ_LINES = 200


@dataclass
class Hit:
    chunk: Chunk
    score: float
    via: str  # bm25 | dense | hybrid | graph


def _doc_text(c: Chunk) -> str:
    return f"{c.path} {c.qualname}\n{c.text}"


class RepoIndex:
    def __init__(self, root: str, chunks: list[Chunk], graph: CodeGraph, file_lines: dict[str, list[str]],
                 dense: DenseIndex | None = None):
        self.root, self.chunks, self.graph, self.file_lines, self.dense = root, chunks, graph, file_lines, dense
        self._by_id = {c.id: c for c in chunks}
        self.bm25 = BM25().fit([c.id for c in chunks], [_doc_text(c) for c in chunks])

    @classmethod
    def build(cls, root: str | Path, encoder=None, query_prefix: str = "") -> "RepoIndex":
        root = Path(root)
        chunks = chunk_repo(root)
        if not chunks:
            raise ValueError(f"no Python files found in {root}")
        file_lines = {p: (root / p).read_text(encoding="utf-8").splitlines() for p in {c.path for c in chunks}}
        dense = None
        if encoder is not None:
            dense = DenseIndex(encoder, query_prefix).fit([c.id for c in chunks], [_doc_text(c) for c in chunks])
        return cls(str(root), chunks, CodeGraph.build(chunks), file_lines, dense)

    def get(self, chunk_id: str) -> Chunk:
        return self._by_id[chunk_id]

    @property
    def files(self) -> list[str]:
        return sorted(self.file_lines)

    def search(self, query: str, k: int = 8, mode: str = "hybrid") -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
        if mode == "dense" and self.dense is None:
            raise ValueError("dense search needs an index built with an encoder")
        if mode == "bm25" or (mode in ("hybrid", "hybrid+graph") and self.dense is None):
            ranking, via = self.bm25.search(query, k), "bm25"
        elif mode == "dense":
            ranking, via = self.dense.search(query, k), "dense"
        else:
            ranking, via = rrf([self.bm25.search(query, 50), self.dense.search(query, 50)], top=k), "hybrid"
        hits = [Hit(self._by_id[i], s, via) for i, s in ranking]
        return self._expand(hits, k) if mode == "hybrid+graph" else hits[:k]

    def _expand(self, hits: list[Hit], k: int) -> list[Hit]:
        """Keep the top k - k//2 hits; fill the other k//2 slots with their graph neighbours, then backfill."""
        keep = hits[:k - k // 2]
        seen = {h.chunk.id for h in keep}
        extra: list[Hit] = []
        for h in keep:
            for nid, rel in self.graph.neighbors(h.chunk.id, limit=20):
                if rel in GRAPH_RELATIONS and nid not in seen and nid in self._by_id:
                    seen.add(nid)
                    extra.append(Hit(self._by_id[nid], 0.5 * h.score, "graph"))
        out = keep + extra[:k // 2]
        out += [h for h in hits[len(keep):] if h.chunk.id not in seen][:k - len(out)]
        return out

    def read(self, path: str, start: int, end: int) -> str | None:
        """Numbered lines `n: text`, or None when the path or range is invalid; end is clipped."""
        lines = self.file_lines.get(path)
        if lines is None or start < 1 or start > len(lines) or end < start:
            return None
        end = min(end, len(lines), start + MAX_READ_LINES - 1)
        return "\n".join(f"{n}: {lines[n - 1]}" for n in range(start, end + 1))

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        meta = {"root": self.root, "has_dense": self.dense is not None,
                "encoder": getattr(self, "encoder_name", None),
                "query_prefix": self.dense.query_prefix if self.dense else ""}
        (folder / "meta.json").write_text(json.dumps(meta))
        (folder / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]))
        (folder / "graph.json").write_text(json.dumps(self.graph.to_dict()))
        (folder / "files.json").write_text(json.dumps(self.file_lines))
        if self.dense is not None:
            self.dense.save(folder / "dense")

    @classmethod
    def load(cls, folder: str | Path, encoder=None) -> "RepoIndex":
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text())
        chunks = [Chunk(**d) for d in json.loads((folder / "chunks.json").read_text())]
        graph = CodeGraph.from_dict(json.loads((folder / "graph.json").read_text()))
        file_lines = json.loads((folder / "files.json").read_text())
        dense = None
        if meta["has_dense"] and encoder is not None:
            dense = DenseIndex(encoder, meta["query_prefix"]).load(folder / "dense")
        idx = cls(meta["root"], chunks, graph, file_lines, dense)
        idx.encoder_name = meta.get("encoder")
        return idx
