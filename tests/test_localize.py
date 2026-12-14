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
