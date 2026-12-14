"""Scripted stand-ins for an LLM endpoint, so agent and CLI tests never touch the network."""
import json

from repolens.llm import ChatResult, ToolCall


def text_result(text: str) -> ChatResult:
    return ChatResult(text, [], 10, 5, 0.01)


def tool_result(name: str, args: dict, call_id: str = "c1") -> ChatResult:
    return ChatResult(None, [ToolCall(call_id, name, json.dumps(args))], 10, 5, 0.01)


class ScriptedClient:
    def __init__(self, responses: list[ChatResult]):
        self.responses = list(responses)
        self.calls: list[dict] = []
        self.model = "scripted"

    def chat(self, messages, tools=None) -> ChatResult:
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        if not self.responses:
            raise AssertionError("ScriptedClient ran out of responses")
        return self.responses.pop(0)
