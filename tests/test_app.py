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
