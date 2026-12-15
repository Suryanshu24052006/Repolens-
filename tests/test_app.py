import importlib.util
from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")

from repolens.index import RepoIndex  # noqa: E402


def _load_app():
    spec = importlib.util.spec_from_file_location("app", Path(__file__).parents[1] / "app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_app_constructs(tinyrepo, tmp_path):
    RepoIndex.build(tinyrepo).save(tmp_path / "ix")
    app = _load_app()
    demo = app.build_app({"tiny": str(tmp_path / "ix")}, lambda: None)
    assert isinstance(demo, gr.Blocks)
    assert app.parse_indexes("a=/x; b = /y") == {"a": "/x", "b": "/y"}


def test_search_answer_lists_hits_with_valid_locations(tinyrepo):
    app = _load_app()
    idx = RepoIndex.build(tinyrepo)
    md, cites = app.search_answer(idx, "cart total price")
    assert cites and "cart.py" in md
    from repolens.citations import parse_citations
    for c in parse_citations(" ".join(cites)):
        assert idx.valid_range(c.path, c.start, c.end)


def test_find_indexes_picks_folders_with_meta(tinyrepo, tmp_path):
    RepoIndex.build(tinyrepo).save(tmp_path / "shop")
    (tmp_path / "empty").mkdir()
    app = _load_app()
    assert app.find_indexes(tmp_path) == {"shop": str(tmp_path / "shop")}
    assert app.find_indexes(tmp_path / "missing") == {}


def _asker(tinyrepo, client_factory, judge_factory=None):
    from fakes import ScriptedClient  # noqa: F401  (fixture helpers live in tests/)
    app = _load_app()
    idx = RepoIndex.build(tinyrepo)
    return app.Asker(lambda name: idx, client_factory, judge_factory or client_factory)


def test_ask_falls_back_to_search_when_the_llm_fails(tinyrepo):
    def broken():
        class C:
            model = "m"

            def chat(self, messages, tools=None):
                raise RuntimeError("Error code: 429 - Rate limit reached on requests per day (RPD)")
        return C()
    body, cites, trace = _asker(tinyrepo, broken)("tiny", "cart total price")
    assert "Best-matching code" in body and cites
    assert "agent is unavailable" in trace.lower()


def test_ask_caches_repeat_questions_and_uses_a_separate_judge(tinyrepo):
    from fakes import ScriptedClient, text_result
    answers = ScriptedClient([text_result("Total is computed in `shop/cart.py:1-3`.")])
    judge = ScriptedClient([text_result("SUPPORTED")])
    ask = _asker(tinyrepo, lambda: answers, lambda: judge)
    first = ask("tiny", "How is the total computed?")
    again = ask("tiny", "  how is the total computed? ")
    assert first == again
    assert len(answers.calls) == 1 and len(judge.calls) == 1
