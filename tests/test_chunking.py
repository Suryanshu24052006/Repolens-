import logging

from repolens.chunking import chunk_file, chunk_repo


def test_chunks_of_cart_have_exact_line_ranges(tinyrepo):
    src = (tinyrepo / "shop/cart.py").read_text()
    got = {(c.id, c.kind, c.start, c.end) for c in chunk_file("shop/cart.py", src)}
    assert got == {
        ("shop/cart.py::<module>", "module", 1, 3),
        ("shop/cart.py::Cart", "class", 4, 4),
        ("shop/cart.py::Cart.__init__", "method", 5, 6),
        ("shop/cart.py::Cart.add", "method", 8, 9),
        ("shop/cart.py::Cart.total", "method", 11, 12),
    }


def test_repo_skips_broken_vendored_huge_and_non_utf8(tinyrepo, caplog):
    caplog.set_level(logging.WARNING)
    (tinyrepo / ".venv").mkdir()
    (tinyrepo / ".venv/x.py").write_text("def hidden(): pass\n")
    (tinyrepo / "big.py").write_text("x = 1\n" * 200_000)  # > 1 MB
    (tinyrepo / "latin.py").write_bytes(b"s = '\xe9'\n")  # not UTF-8
    paths = {c.path for c in chunk_repo(tinyrepo)}
    assert paths == {"shop/pricing.py", "shop/cart.py", "shop/discounts.py"}
    assert "shop/broken.py" in caplog.text
