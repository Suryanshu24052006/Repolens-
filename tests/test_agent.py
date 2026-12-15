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


def test_read_tool_needs_only_a_path(tinyrepo):
    # Strict providers (Groq) reject a tool call that omits a "required" property, so start/end must be optional.
    from repolens.agent import TOOLS, run_tool
    read_schema = next(t["function"]["parameters"] for t in TOOLS if t["function"]["name"] == "read")
    assert read_schema["required"] == ["path"]
    idx = RepoIndex.build(tinyrepo)
    path = next(p for p, lines in idx.file_lines.items() if len(lines) >= 3)
    _, out = run_tool("read", f'{{"path": "{path}"}}', idx, "bm25")
    assert out.splitlines()[1].startswith("1: ")
    _, out = run_tool("read", f'{{"path": "{path}", "start": 2}}', idx, "bm25")
    assert out.splitlines()[1].startswith("2: ")


def test_forced_final_answer_carries_evidence_as_plain_text(tinyrepo):
    # Strict providers reject a no-tools request whose history holds tool calls ("Tool choice is none, but model
    # called a tool"), so the forced final turn must restate the evidence without tool messages.
    idx = RepoIndex.build(tinyrepo)
    client = ScriptedClient([tool_result("search", {"query": "cart total"}, "a"),
                             tool_result("search", {"query": "discount"}, "b"), text_result("Done.")])
    answer("Where is billing?", idx, client, max_steps=2)
    last = client.calls[-1]
    assert last["tools"] is None
    assert all(m["role"] in ("system", "user", "assistant") and "tool_calls" not in m for m in last["messages"])
    evidence = last["messages"][-1]["content"]
    assert "Where is billing?" in str(last["messages"]) and "cart" in evidence.lower()
