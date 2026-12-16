from repolens.llm import ChatClient


def test_client_retries_rate_limits_patiently(monkeypatch):
    # Free tiers (Groq: 8,000 tokens/minute) answer 429 with a short retry-after; 2 SDK retries lose rows.
    monkeypatch.delenv("REPOLENS_MAX_RETRIES", raising=False)
    assert ChatClient(base_url="http://localhost:1", model="m").client.max_retries >= 8
    monkeypatch.setenv("REPOLENS_MAX_RETRIES", "3")
    assert ChatClient(base_url="http://localhost:1", model="m").client.max_retries == 3


def test_plain_request_retries_once_when_model_calls_a_tool_anyway():
    from types import SimpleNamespace as NS
    c = ChatClient(base_url="http://localhost:1", model="m")
    sent = []

    def create(**kw):
        sent.append(kw)
        if len(sent) == 1:
            raise RuntimeError("Error code: 400 - Tool choice is none, but model called a tool")
        msg = NS(content="plain answer", tool_calls=None)
        return NS(choices=[NS(message=msg)], usage=NS(prompt_tokens=3, completion_tokens=2))

    c.client = NS(chat=NS(completions=NS(create=create)))
    r = c.chat([{"role": "user", "content": "q"}])
    assert r.content == "plain answer" and len(sent) == 2
    assert "plain text" in sent[1]["messages"][-1]["content"].lower()


def _fake(c, errors):
    from types import SimpleNamespace as NS
    sent = []

    def create(**kw):
        sent.append(kw)
        if len(sent) <= errors:
            raise RuntimeError("Error code: 400 - tool call validation failed: parameters for tool search did not "
                               "match schema: errors: [missing properties: 'query']")
        call = NS(id="1", function=NS(name="search", arguments='{"query": "x"}'))
        return NS(choices=[NS(message=NS(content=None, tool_calls=[call]))], usage=NS(prompt_tokens=1, completion_tokens=1))

    c.client = NS(chat=NS(completions=NS(create=create)))
    return sent


def test_rejected_tool_call_is_fed_back_and_retried():
    c = ChatClient(base_url="http://localhost:1", model="m")
    sent = _fake(c, errors=2)
    r = c.chat([{"role": "user", "content": "q"}], tools=[{"type": "function"}])
    assert r.tool_calls[0].arguments == '{"query": "x"}' and len(sent) == 3
    assert "missing properties: 'query'" in sent[1]["messages"][-1]["content"]
    assert len(sent[2]["messages"]) == 2  # the hint replaces, not piles up


def test_rejected_tool_call_gives_up_after_a_few_tries():
    import pytest
    c = ChatClient(base_url="http://localhost:1", model="m")
    sent = _fake(c, errors=99)
    with pytest.raises(RuntimeError):
        c.chat([{"role": "user", "content": "q"}], tools=[{"type": "function"}])
    assert len(sent) == 4
