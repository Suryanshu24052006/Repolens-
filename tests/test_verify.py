from fakes import ScriptedClient, text_result

from repolens.agent import Answer
from repolens.citations import parse_citations
from repolens.index import RepoIndex
from repolens.verify import split_claims, supported_rate, verify


def test_verdicts_cover_every_status(tinyrepo):
    idx = RepoIndex.build(tinyrepo)
    text = ("Tax is 18% (`shop/pricing.py:1`). Carts hold items (`shop/cart.py:5-6`). "
            "It uses Redis. Ghosts live here (`shop/ghost.py:1-2`). Odd claim (`shop/cart.py:8`).")
    judge = ScriptedClient([text_result('{"supported": true}'), text_result('{"supported": false}'),
                            text_result("maybe?")])
    a = Answer("q", text, parse_citations(text), [], True, 0, 0, 0.0)
    verdicts = verify(a, idx, judge)
    assert [v.status for v in verdicts] == [
        "supported", "unsupported", "no_citation", "invalid_citation", "unknown"]
    assert supported_rate(verdicts) == 0.2
    assert "TAX_RATE = 0.18" in judge.calls[0]["messages"][-1]["content"]


def test_split_claims_keeps_dotted_paths_whole():
    claims = split_claims("Uses `a/b.py:1`. Then c.py:2 runs!")
    assert [c.sentence for c in claims] == ["Uses `a/b.py:1`.", "Then c.py:2 runs!"]
    assert [len(c.citations) for c in claims] == [1, 1]


def test_not_found_answer_is_fully_supported(tinyrepo):
    idx = RepoIndex.build(tinyrepo)
    a = Answer("q", "NOT FOUND", [], [], False, 0, 0, 0.0)
    assert verify(a, idx, ScriptedClient([])) == [] and supported_rate([], a) == 1.0


def test_cohen_kappa_perfect_chance_and_partial_agreement():
    from repolens.metrics import cohen_kappa

    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0
    # 8 of 10 agree; both raters say yes 5 times -> chance agreement 0.5 -> kappa 0.6
    a = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    b = [1, 1, 1, 1, 0, 1, 0, 0, 0, 0]
    assert abs(cohen_kappa(a, b) - 0.6) < 1e-9
    assert cohen_kappa([1, 1], [1, 1]) == 1.0  # one class only: identical labels count as full agreement
