"""Thin client for any OpenAI-compatible chat endpoint (OpenAI, Ollama, Groq, OpenRouter, vLLM, ...)."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string, as the model produced it


@dataclass
class ChatResult:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


BAD_CALL_RETRIES = 3
BAD_CALL_MARKERS = ("tool call validation failed", "Parsing failed", "failed_generation")


class ChatClient:
    """Reads REPOLENS_BASE_URL, REPOLENS_API_KEY and REPOLENS_MODEL when arguments are None."""

    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None,
                 temperature: float = 0.0):
        from openai import OpenAI

        self.model = model or os.environ.get("REPOLENS_MODEL")
        if not self.model:
            raise ValueError("no model: pass --model or set REPOLENS_MODEL")
        self.client = OpenAI(base_url=base_url or os.environ.get("REPOLENS_BASE_URL"),
                             api_key=api_key or os.environ.get("REPOLENS_API_KEY") or "not-needed",
                             max_retries=int(os.environ.get("REPOLENS_MAX_RETRIES", "10")))
        self.temperature = temperature

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResult:
        kwargs = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            kwargs["tools"] = tools
        t0 = time.perf_counter()
        for attempt in range(BAD_CALL_RETRIES + 1):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except Exception as e:
                err = str(e)
                # Some models (gpt-oss) emit a tool call even when none are offered; strict providers reject that.
                if not tools and "called a tool" in err and attempt == 0:
                    kwargs["messages"] = [*messages, {"role": "user", "content": "No tools are available. Reply in plain text."}]
                    continue
                # Strict providers reject a malformed tool call (missing arguments, unparsable output) with a 400.
                # Tell the model what was wrong and let it try again, as run_tool does for bad arguments.
                if tools and attempt < BAD_CALL_RETRIES and any(m in err for m in BAD_CALL_MARKERS):
                    hint = ("Your last reply was rejected: " + err[:300] + "\nCall a tool with all required arguments "
                            "as valid JSON, or answer in plain text.")
                    kwargs["messages"] = [*messages, {"role": "user", "content": hint}]
                    continue
                raise
        msg = resp.choices[0].message
        calls = [ToolCall(c.id, c.function.name, c.function.arguments or "{}") for c in (msg.tool_calls or [])]
        usage = resp.usage
        return ChatResult(msg.content, calls, getattr(usage, "prompt_tokens", 0) or 0,
                          getattr(usage, "completion_tokens", 0) or 0, time.perf_counter() - t0)
