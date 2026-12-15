from repolens.chunking import chunk_repo
from repolens.graph import CodeGraph


def test_call_resolved_through_import_not_same_name(tinyrepo):
    g = CodeGraph.build(chunk_repo(tinyrepo))
    n = dict(g.neighbors("shop/cart.py::Cart.total"))
    assert n["shop/pricing.py::apply_tax"] == "calls"
    assert "shop/discounts.py::apply_tax" not in n
    assert n["shop/cart.py::Cart"] == "defined_in"


def test_module_import_edges_and_round_trip(tinyrepo):
    g = CodeGraph.build(chunk_repo(tinyrepo))
    assert ("shop/pricing.py::<module>", "imports") in g.neighbors("shop/cart.py::<module>")
    g2 = CodeGraph.from_dict(g.to_dict())
    assert g2.neighbors("shop/pricing.py::apply_tax") == g.neighbors("shop/pricing.py::apply_tax")


def test_unresolved_name_links_to_few_definitions_only(tmp_path):
    from repolens.chunking import chunk_file
    files = {f"m{i}.py": "def helper():\n    return 1\n" for i in range(4)}
    files["a.py"] = "def run():\n    return helper()\n"
    files["b.py"] = "def go():\n    return solo()\n"
    files["c.py"] = "def solo():\n    return 2\n"
    chunks = [c for p, s in files.items() for c in chunk_file(p, s)]
    g = CodeGraph.build(chunks)
    assert dict(g.neighbors("b.py::go")).get("c.py::solo") == "calls"   # 1 candidate: linked
    assert not any(r == "calls" for _, r in g.neighbors("a.py::run"))  # 4 candidates: none


def test_method_call_on_annotated_parameter_is_linked():
    from repolens.chunking import chunk_file
    files = {
        "bank/accounts.py": "class Account:\n    def withdraw(self, x):\n        return x\n\n"
                            "    def deposit(self, x):\n        return x\n",
        "bank/transfer.py": "from .accounts import Account\n\n\ndef transfer(src: Account, dst: 'Account', amount):\n"
                            "    src.withdraw(amount)\n    dst.deposit(amount)\n    amount.deposit(1)\n",
    }
    chunks = [c for p, s in files.items() for c in chunk_file(p, s)]
    calls = {t for t, r in CodeGraph.build(chunks).neighbors("bank/transfer.py::transfer") if r == "calls"}
    assert calls == {"bank/accounts.py::Account.withdraw", "bank/accounts.py::Account.deposit"}
