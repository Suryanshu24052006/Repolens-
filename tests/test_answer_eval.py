import json
from pathlib import Path

from fakes import ScriptedClient, text_result

from repolens.agent import Answer
from repolens.citations import parse_citations
from repolens.evals.answer import hybrid_single_answer, long_context_answer, score_answer
from repolens.index import RepoIndex

QUESTIONS = Path(__file__).parents[1] / "data" / "questions.jsonl"


def test_questions_file_schema():
    rows = [json.loads(l) for l in QUESTIONS.read_text().splitlines() if l.strip()]
    assert len(rows) >= 20 and len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert set(r) == {"id", "repo", "commit", "question", "answerable", "gold"}
        assert len(r["commit"]) == 40
        if r["answerable"]:
            assert r["gold"] and all(1 <= g["start"] <= g["end"] and g["path"].endswith(".py") for g in r["gold"])
        else:
            assert r["gold"] == []
    unanswerable = sum(not r["answerable"] for r in rows)
    assert 0.05 <= unanswerable / len(rows) <= 0.15  # a few "not in this repo" questions, not a majority


def _ans(text):
    return Answer("q", text, parse_citations(text), [], text != "NOT FOUND", 0, 0, 0.0)


def test_score_answer_hit_and_not_found():
    q = {"answerable": True, "gold": [{"path": "shop/pricing.py", "start": 1, "end": 2}]}
    s = score_answer(_ans("Rate (`shop/pricing.py:1`)."), [], q)
    assert s["citation_hit"] == 1.0 and s["correct_not_found"] is None
    miss = score_answer(_ans("Elsewhere (`shop/cart.py:5`)."), [], q)
    assert miss["citation_hit"] == 0.0
    u = score_answer(_ans("NOT FOUND"), [], {"answerable": False, "gold": []})
    assert u["correct_not_found"] == 1.0 and u["citation_hit"] == 1.0 and u["supported_rate"] == 1.0


def test_baselines_send_numbered_code_in_one_call(tinyrepo):
    idx = RepoIndex.build(tinyrepo)
    client = ScriptedClient([text_result("Rate (`shop/pricing.py:1`)."), text_result("NOT FOUND")])
    a = hybrid_single_answer("tax rate", idx, client)
    assert a.citations and client.calls[0]["tools"] is None
    assert "1: TAX_RATE = 0.18" in client.calls[0]["messages"][-1]["content"]
    b = long_context_answer("anything", idx, client)
    assert "shop/cart.py" in client.calls[1]["messages"][-1]["content"] and not b.found
    assert long_context_answer("q", idx, client, max_chars=10) is None


def _q(i):
    return {"id": f"q{i}", "repo": "r", "commit": "c", "question": "tax rate", "answerable": True,
            "gold": [{"path": "shop/pricing.py", "start": 1, "end": 1}]}


def test_run_answering_skips_done_rows(tinyrepo):
    from repolens.evals.answer import run_answering
    idx = RepoIndex.build(tinyrepo)
    client = ScriptedClient([text_result("NOT FOUND")])
    rows = run_answering([_q(1), _q(2)], ["m"], ["hybrid-single"], ScriptedClient([]), lambda m: client,
                         lambda r, c: idx, skip={("q1", "m", "hybrid-single")})
    assert [r["id"] for r in rows] == ["q2"] and len(client.calls) == 1


def test_run_answering_stops_at_a_daily_limit(tinyrepo):
    from repolens.evals.answer import DailyLimitReached, run_answering

    class Exhausted:
        model = "m"

        def chat(self, messages, tools=None):
            raise RuntimeError("Error code: 429 - Rate limit reached on requests per day (RPD): Limit 100, Used 100")

    idx = RepoIndex.build(tinyrepo)
    written = []
    try:
        run_answering([_q(1), _q(2)], ["m"], ["hybrid-single"], ScriptedClient([]), lambda m: Exhausted(),
                      lambda r, c: idx, on_row=written.append)
        raise AssertionError("expected DailyLimitReached")
    except DailyLimitReached:
        pass
    assert written == []  # no error rows recorded for work that simply has not run yet


def test_score_answer_keeps_the_answer_and_each_claim_verdict_for_auditing_the_judge():
    from repolens.verify import Verdict, split_claims

    a = _ans("Rate is 18% (`shop/pricing.py:1`). Done.")
    claims = split_claims(a.text)
    verdicts = [Verdict(claims[0], "supported"), Verdict(claims[1], "no_citation")]
    s = score_answer(a, verdicts, {"answerable": True, "gold": []})
    assert s["answer"] == a.text
    assert s["claims"] == [
        {"sentence": claims[0].sentence, "citations": ["shop/pricing.py:1-1"], "status": "supported"},
        {"sentence": "Done.", "citations": [], "status": "no_citation"},
    ]
