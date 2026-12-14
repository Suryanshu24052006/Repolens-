import pytest

from repolens.index import RepoIndex


def test_graph_mode_pulls_in_callee(tinyrepo, hash_encoder):
    idx = RepoIndex.build(tinyrepo, hash_encoder)
    ids = [h.chunk.id for h in idx.search("cart total", k=4, mode="hybrid+graph")]
    assert "shop/pricing.py::apply_tax" in ids


def test_read_clips_and_rejects(tinyrepo):
    idx = RepoIndex.build(tinyrepo)
    assert idx.read("shop/pricing.py", 4, 99).splitlines()[0].startswith("4")
    assert idx.read("nope.py", 1, 2) is None
    assert idx.read("shop/pricing.py", 50, 60) is None


def test_save_load_round_trip(tinyrepo, tmp_path, hash_encoder):
    idx = RepoIndex.build(tinyrepo, hash_encoder)
    idx.save(tmp_path / "ix")
    idx2 = RepoIndex.load(tmp_path / "ix", hash_encoder)
    assert [h.chunk.id for h in idx2.search("tax")] == [h.chunk.id for h in idx.search("tax")]


def test_empty_repo_errors(tmp_path):
    with pytest.raises(ValueError, match="no Python files"):
        RepoIndex.build(tmp_path)


def test_bm25_only_index_rejects_dense_modes(tinyrepo):
    idx = RepoIndex.build(tinyrepo)
    assert idx.search("tax", mode="hybrid")  # falls back to bm25 when no encoder
    with pytest.raises(ValueError, match="dense"):
        idx.search("tax", mode="dense")
