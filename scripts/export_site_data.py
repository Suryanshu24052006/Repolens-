"""Export saved demo indexes as JSON for the website's in-browser search demo.

The site runs the same BM25 scoring as repolens: each query term's posting list holds its precomputed
BM25 weight per chunk, so the browser only tokenizes the query and adds weights. No server, no key.
Usage: python scripts/export_site_data.py demo_indexes site/data
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from repolens.index import RepoIndex

RELATIONS = ("calls", "called_by", "imports", "imported_by")
MAX_NEIGHBORS = 8


def export_repo(index_dir) -> dict:
    idx = RepoIndex.load(index_dir)
    pos = {c.id: i for i, c in enumerate(idx.chunks)}
    w = idx.bm25.weights  # terms x chunks
    postings = {}
    for term, row in idx.bm25.vec.vocabulary_.items():
        lo, hi = w.indptr[row], w.indptr[row + 1]
        postings[term] = [[int(j), round(float(v), 6)] for j, v in zip(w.indices[lo:hi], w.data[lo:hi], strict=False)]
    neighbors = [[[pos[n], rel] for n, rel in idx.graph.neighbors(c.id, limit=50) if rel in RELATIONS and n in pos]
                 [:MAX_NEIGHBORS] for c in idx.chunks]
    # The browser agent's neighbors tool sees what the Python agent sees: every relation, up to 20.
    graph = [[[pos[n], rel] for n, rel in idx.graph.neighbors(c.id, limit=20) if n in pos] for c in idx.chunks]
    chunks = [{"id": c.id, "path": c.path, "qualname": c.qualname, "kind": c.kind, "start": c.start, "end": c.end,
               "text": c.text} for c in idx.chunks]
    files = {p: list(lines) for p, lines in idx.file_lines.items()}
    return {"chunks": chunks, "postings": postings, "neighbors": neighbors, "graph": graph, "files": files}


def main(argv: list[str] | None = None) -> int:
    src, out = map(Path, (argv or sys.argv[1:]) or ["demo_indexes", "site/data"])
    out.mkdir(parents=True, exist_ok=True)
    for d in sorted(p for p in src.iterdir() if (p / "meta.json").exists()):
        data = export_repo(d)
        (out / f"{d.name}.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        print(f"{d.name}: {len(data['chunks'])} chunks, {len(data['postings'])} terms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
