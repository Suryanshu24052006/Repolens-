import importlib.util
from pathlib import Path

from repolens.index import RepoIndex
from repolens.sparse import code_tokens


def _exporter():
    spec = importlib.util.spec_from_file_location(
        "export_site_data", Path(__file__).parents[1] / "scripts" / "export_site_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rank(data: dict, query: str) -> list[str]:
    """The scorer the website runs in JavaScript: sum each distinct query term's posting weights."""
    scores: dict[int, float] = {}
    for term in set(code_tokens(query)):
        for i, w in data["postings"].get(term, []):
            scores[i] = scores.get(i, 0.0) + w
    order = sorted(scores, key=lambda i: (-scores[i], i))
    return [f'{data["chunks"][i]["path"]}::{data["chunks"][i]["qualname"]}' for i in order if scores[i] > 0]


def test_exported_postings_rank_like_python_bm25(tinyrepo, tmp_path):
    RepoIndex.build(tinyrepo).save(tmp_path / "ix")
    idx = RepoIndex.load(tmp_path / "ix")
    data = _exporter().export_repo(tmp_path / "ix")
    for q in ("cart total price", "apply discount", "PriceRule tax", "nothing matches zzz"):
        assert _rank(data, q) == [h.chunk.id for h in idx.search(q, k=50, mode="bm25")]


def test_exported_chunks_carry_code_and_graph_neighbours(tinyrepo, tmp_path):
    RepoIndex.build(tinyrepo).save(tmp_path / "ix")
    data = _exporter().export_repo(tmp_path / "ix")
    c = data["chunks"][0]
    assert {"path", "qualname", "kind", "start", "end", "text"} <= set(c)
    assert len(data["neighbors"]) == len(data["chunks"])
    pairs = [(j, rel) for ns in data["neighbors"] for j, rel in ns]
    assert pairs and all(0 <= j < len(data["chunks"]) and rel in ("calls", "called_by", "imports", "imported_by")
                         for j, rel in pairs)


def test_export_includes_file_lines_and_chunk_ids_for_the_browser_agent(tinyrepo, tmp_path):
    RepoIndex.build(tinyrepo).save(tmp_path / "ix")
    idx = RepoIndex.load(tmp_path / "ix")
    data = _exporter().export_repo(tmp_path / "ix")
    assert data["files"] == {p: list(lines) for p, lines in idx.file_lines.items()}
    assert [c["id"] for c in data["chunks"]] == [c.id for c in idx.chunks]
    want = [[(c2.id, rel) for c2, rel in ((idx.get(n), r) for n, r in idx.graph.neighbors(c.id, limit=20))]
            for c in idx.chunks]
    assert [[(data["chunks"][j]["id"], rel) for j, rel in g] for g in data["graph"]] == want
