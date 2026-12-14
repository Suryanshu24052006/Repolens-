from repolens.chunking import chunk_file
from repolens.evals.localize import file_ranking, score_instance
from repolens.evals.patches import changed_ranges, gold_for

PATCH = """--- a/pkg/m.py
+++ b/pkg/m.py
@@ -3,4 +3,5 @@ def f():
     a = 1
-    b = 2
+    b = 3
     c = 4
+    d = 5
     return a
"""

NEW_FILE = """--- /dev/null
+++ b/pkg/new.py
@@ -0,0 +1,2 @@
+def g():
+    return 1
"""


def test_changed_ranges_marks_removed_and_insertion_points():
    assert changed_ranges(PATCH) == {"pkg/m.py": [(4, 4), (6, 6)]}


def test_new_files_have_no_original_lines():
    assert changed_ranges(NEW_FILE + PATCH) == {"pkg/m.py": [(4, 4), (6, 6)]}


def test_gold_chunks_overlap_changed_lines():
    src = "X = 1\n\n\ndef f():\n    a = 1\n    b = 2\n\n\ndef g():\n    pass\n"
    chunks = chunk_file("pkg/m.py", src)
    files, ids = gold_for(chunks, {"pkg/m.py": [(6, 6)]})
    assert files == {"pkg/m.py"} and ids == {"pkg/m.py::f"}


def test_file_ranking_and_scores():
    ranked = ["a.py::f", "a.py::g", "b.py::h", "c.py::<module>"]
    assert file_ranking(ranked) == ["a.py", "b.py", "c.py"]
    s = score_instance(ranked, {"b.py"}, {"b.py::h"})
    assert s["file_r@1"] == 0.0 and s["file_r@5"] == 1.0 and s["chunk_mrr@10"] == 1 / 3


# --- resume and shards ---
import json

import pytest

from repolens.evals import localize
from repolens.index import RepoIndex


def test_shard_splits_sample_into_disjoint_parts():
    items = list(range(10))
    assert localize.shard(items, 1, 3) == [1, 4, 7]
    assert sorted(sum((localize.shard(items, i, 3) for i in range(3)), [])) == items


def test_parse_shard():
    assert localize.parse_shard("2/4") == (2, 4)
    for bad in ("4/4", "x/2", "1"):
        with pytest.raises(ValueError):
            localize.parse_shard(bad)


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_load_rows_keeps_one_row_per_pair_and_prefers_success(tmp_path):
    ok = {"instance_id": "a", "system": "bm25", "file_r@5": 1.0}
    _write_jsonl(tmp_path / "r.jsonl", [{"instance_id": "a", "system": "bm25", "error": "boom"}, ok,
                                        {"instance_id": "b", "system": "bm25", "error": "boom"}])
    rows = localize.load_rows([tmp_path / "r.jsonl", tmp_path / "missing.jsonl"])
    assert ok in rows and len(rows) == 2
    assert localize.done_pairs(rows) == {("a", "bm25")}


def test_run_localization_skips_finished_pairs_without_reindexing(tmp_path, tinyrepo, monkeypatch):
    calls = []

    def fake_checkout(repo, *a, **kw):
        calls.append(repo)
        return RepoIndex.build(tinyrepo)

    monkeypatch.setattr(localize, "checkout_index", fake_checkout)
    inst = lambda i: {"instance_id": i, "repo": f"r/{i}", "base_commit": "c", "patch": PATCH,
                      "problem_statement": "cart total price"}
    rows = localize.run_localization([inst("done"), inst("half")], ["bm25", "hybrid"], tmp_path, None,
                                     skip={("done", "bm25"), ("done", "hybrid"), ("half", "bm25")})
    assert calls == ["r/half"]
    assert [(r["instance_id"], r["system"]) for r in rows] == [("half", "hybrid")]


def test_main_merge_writes_report_from_shard_files(tmp_path):
    m = {"file_r@1": 1.0, "file_r@5": 1.0, "file_r@10": 1.0, "chunk_r@10": 0.0, "chunk_mrr@10": 0.0}
    _write_jsonl(tmp_path / "s0.jsonl", [{"instance_id": "a", "system": "bm25", **m}])
    _write_jsonl(tmp_path / "s1.jsonl", [{"instance_id": "b", "system": "bm25", **m}])
    out = tmp_path / "report.md"
    assert localize.main(["--merge", str(tmp_path / "s0.jsonl"), str(tmp_path / "s1.jsonl"), "--out", str(out)]) == 0
    assert "Localization on 2 SWE-bench Lite instances" in out.read_text()


def test_report_rows_are_limited_to_the_current_sample():
    rows = [{"instance_id": "a", "system": "bm25"}, {"instance_id": "old", "system": "bm25"}]
    assert localize.rows_for(rows, [{"instance_id": "a"}]) == [rows[0]]
