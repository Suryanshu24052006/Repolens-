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
