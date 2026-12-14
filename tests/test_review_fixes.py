"""Regression tests for the findings of the whole-branch review."""
import json

from fakes import ScriptedClient, text_result

from repolens.chunking import chunk_file, chunk_repo
from repolens.evals.answer import run_answering, score_answer, write_report
from repolens.evals.localize import index_key
from repolens.evals.patches import changed_ranges
from repolens.graph import CodeGraph
from repolens.index import RepoIndex
from repolens.agent import Answer
from repolens.citations import parse_citations


def test_graph_neighbours_reach_the_top_ranks_at_large_k(tinyrepo):
    idx = RepoIndex.build(tinyrepo)
    hits = idx.search("cart total", k=50, mode="hybrid+graph")
    assert any(h.via == "graph" for h in hits[:4])


def test_form_feed_does_not_shift_line_numbers(tmp_path):
    src = "import os\n\x0c\ndef a():\n    return 1\n"
    (tmp_path / "f.py").write_text(src, encoding="utf-8")
    a = next(c for c in chunk_file("f.py", src) if c.qualname == "a")
    assert (a.start, a.end) == (3, 4) and a.text.startswith("def a():")
    assert RepoIndex.build(tmp_path).read("f.py", 3, 3) == "3: def a():"


def test_deeply_nested_or_bom_files_do_not_abort_indexing(tmp_path):
    (tmp_path / "deep.py").write_text("x = " + "+".join(["1"] * 20000) + "\n")
    (tmp_path / "bom.py").write_bytes("\ufeffdef b():\n    return 2\n".encode("utf-8"))
    (tmp_path / "ok.py").write_text("def ok():\n    return 1\n")
    paths = {c.path for c in chunk_repo(tmp_path)}
    assert {"ok.py", "bom.py"} <= paths


def test_column_zero_string_keeps_call_edges():
    src = 'def helper():\n    return 1\n\n\nclass K:\n    def m(self):\n        q = """\nSELECT 1\n"""\n        return helper()\n'
    g = CodeGraph.build(chunk_file("k.py", src))
    assert dict(g.neighbors("k.py::K.m")).get("k.py::helper") == "calls"


def test_duplicate_names_get_unique_ids():
    src = "class A:\n    @property\n    def x(self):\n        return 1\n\n    @x.setter\n    def x(self, v):\n        pass\n"
    ids = [c.id for c in chunk_file("a.py", src)]
    assert len(ids) == len(set(ids)) and "a.py::A.x#2" in ids


def test_removed_line_that_looks_like_a_header():
    patch = "--- a/p.py\n+++ b/p.py\n@@ -1,3 +1,2 @@\n a\n--- note\n b\n"
    assert changed_ranges(patch) == {"p.py": [(2, 2)]}


def test_module_code_after_first_def_is_chunked():
    src = "def a():\n    pass\n\nX = 1\n\ndef b():\n    pass\n"
    gap = [c for c in chunk_file("m.py", src) if c.kind == "module"]
    assert [(c.start, c.end) for c in gap] == [(3, 5)]


class _Failing:
    model = "f"

    def __init__(self):
        self.n = 0

    def chat(self, messages, tools=None):
        self.n += 1
        if self.n == 1:
            raise RuntimeError("rate limited")
        return text_result("Rate (`shop/pricing.py:1`).")


def test_eval_survives_api_errors_and_streams_rows(tinyrepo, tmp_path):
    idx = RepoIndex.build(tinyrepo)
    qs = [{"id": f"q{i}", "repo": "r", "commit": "c", "question": "tax?", "answerable": True,
           "gold": [{"path": "shop/pricing.py", "start": 1, "end": 1}]} for i in range(2)]
    streamed = []
    judge = ScriptedClient([text_result('{"supported": true}')])
    rows = run_answering(qs, ["f"], ["hybrid-single"], judge, lambda m: _Failing(), lambda r, c: idx,
                         on_row=streamed.append)
    assert [("error" in r) for r in rows] == [True, False] and streamed == rows
    text = write_report(rows, tmp_path / "a.md", "j")
    assert "1 errors" in text


def test_citation_past_end_of_file_does_not_hit(tinyrepo):
    idx = RepoIndex.build(tinyrepo)
    text = "Rate (`shop/pricing.py:1-99999`)."
    a = Answer("q", text, parse_citations(text), [], True, 0, 0, 0.0)
    q = {"answerable": True, "gold": [{"path": "shop/pricing.py", "start": 1, "end": 2}]}
    assert score_answer(a, [], q, index=idx)["citation_hit"] == 0.0
    from repolens.verify import verify
    assert [v.status for v in verify(a, idx, ScriptedClient([]))] == ["invalid_citation"]


def test_index_cache_key_depends_on_encoder():
    assert index_key("o/r", "a" * 40, None) != index_key("o/r", "a" * 40, "BAAI/bge-small-en-v1.5")
