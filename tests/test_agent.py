from fakes import ScriptedClient, text_result, tool_result

from repolens.agent import answer
from repolens.citations import Citation, parse_citations
from repolens.index import RepoIndex
from repolens.llm import ChatResult, ToolCall


def test_agent_searches_reads_then_answers_with_citation(tinyrepo):
    idx = RepoIndex.build(tinyrepo)
    client = ScriptedClient([
        tool_result("search", {"query": "tax"}),
        tool_result("read", {"path": "shop/pricing.py", "start": 1, "end": 6}),
        text_result("Tax is 18% (`shop/pricing.py:1`), applied by apply_tax (`shop/pricing.py:4-5`)."),
    ])
    a = answer("What is the tax rate?", idx, client)
    assert [s.tool for s in a.trace] == ["search", "read"]
    assert a.citations == [Citation("shop/pricing.py", 1, 1), Citation("shop/pricing.py", 4, 5)]
    assert a.found
    tool_msgs = [m for m in client.calls[2]["messages"] if m["role"] == "tool"]
    assert "shop/pricing.py" in tool_msgs[0]["content"] and "TAX_RATE" in tool_msgs[1]["content"]


def test_bad_tool_json_and_budget_force_final_answer(tinyrepo):
    idx = RepoIndex.build(tinyrepo)
    looping = [ChatResult(None, [ToolCall("1", "search", "{not json")], 1, 1, 0.0)] * 2
    client = ScriptedClient(looping + [text_result("NOT FOUND")])
    a = answer("Where is billing?", idx, client, max_steps=2)
    assert not a.found and a.trace[0].result_preview.startswith("ERROR:")
    assert client.calls[-1]["tools"] is None
    assert a.prompt_tokens == 12


def test_unknown_tool_is_an_error_message(tinyrepo):
    idx = RepoIndex.build(tinyrepo)
    client = ScriptedClient([tool_result("delete_repo", {}), text_result("NOT FOUND")])
    a = answer("q", idx, client)
    assert a.trace[0].result_preview.startswith("ERROR: unknown tool")


def test_parse_citations_formats():
    text = "See `a/b.py:3-7` and c.py:9, not README.md:2."
    assert parse_citations(text) == [Citation("a/b.py", 3, 7), Citation("c.py", 9, 9)]
