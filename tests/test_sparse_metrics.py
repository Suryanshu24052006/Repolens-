from repolens.chunking import chunk_repo
from repolens.metrics import mrr_at_k, paired_randomization_test, recall_at_k
from repolens.sparse import BM25, code_tokens, rrf


def test_code_tokens_split_identifiers():
    assert code_tokens("applyTax(cart_total)") == ["applytax", "apply", "tax", "cart_total", "cart", "total"]


def test_bm25_finds_tax_code(tinyrepo):
    chunks = chunk_repo(tinyrepo)
    bm = BM25().fit([c.id for c in chunks], [c.text for c in chunks])
    assert bm.search("tax rate", k=3)[0][0] in {"shop/pricing.py::<module>", "shop/pricing.py::apply_tax"}


def test_rrf_rewards_agreement():
    fused = rrf([[("a", 9), ("b", 8)], [("b", 5), ("c", 4)]])
    assert fused[0][0] == "b"


def test_metrics_by_hand():
    assert recall_at_k(["x", "a", "y"], {"a", "b"}, 2) == 0.5
    assert mrr_at_k(["x", "a"], {"a"}, 10) == 0.5
    assert paired_randomization_test([0.0] * 20, [1.0] * 20) < 0.01
