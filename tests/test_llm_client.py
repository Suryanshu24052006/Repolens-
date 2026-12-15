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
