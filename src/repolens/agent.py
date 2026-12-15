"""The answer loop: the LLM searches, reads and follows the code graph with tools, then answers with citations."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .citations import Citation, parse_citations
from .index import RepoIndex

SYSTEM = """You answer questions about one Python code repository, using only code you have looked at.
Tools: search(query) finds relevant functions and classes; read(path, start, end) shows numbered lines;
neighbors(chunk_id) lists what a function calls, what calls it, and what a module imports.
Search first, read the code you rely on, and follow neighbors when the answer spans several files.
Answer in at most 6 sentences. End every factual sentence with a citation in exactly this form:
`path/to/file.py:START-END` (or `path/to/file.py:LINE`), using line numbers you have read.
If the repository does not contain the answer, reply with exactly: NOT FOUND"""

FORCE_FINAL = "Answer now using only what you have read."
MAX_TOOL_CHARS = 4000

TOOLS = [
    {"type": "function", "function": {
        "name": "search", "description": "Find the functions, methods and classes most relevant to a query.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "read", "description": "Read numbered lines of a file (at most 200 lines; start defaults to 1).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "neighbors", "description": "List calls, callers, imports and the enclosing class of a chunk id.",
        "parameters": {"type": "object", "properties": {"chunk_id": {"type": "string"}}, "required": ["chunk_id"]}}},
]


@dataclass
class Step:
    tool: str
    arguments: dict
    result_preview: str


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation]
    trace: list[Step] = field(default_factory=list)
    found: bool = True
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


def _loc(index: RepoIndex, chunk_id: str) -> str:
    c = index.get(chunk_id)
    return f"[{c.id}] {c.path}:{c.start}-{c.end} ({c.kind})"


def run_tool(name: str, raw_args: str, index: RepoIndex, mode: str) -> tuple[dict, str]:
    """Execute one tool call; problems come back as text starting with 'ERROR:' instead of raising."""
    try:
        args = json.loads(raw_args or "{}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
    except ValueError as e:
        return {}, f"ERROR: invalid JSON arguments ({e})"
    try:
        if name == "search":
            hits = index.search(str(args["query"]), k=8, mode=mode)
            if not hits:
                return args, "No matches."
            return args, "\n".join(
                f"{_loc(index, h.chunk.id)} via {h.via}\n    "
                + "\n    ".join([l for l in h.chunk.text.splitlines() if l.strip()][:3]) for h in hits)
        if name == "read":
            path = str(args["path"])
            start = int(args.get("start") or 1)
            end = int(args.get("end") or start + 199)
            text = index.read(path, start, end)
            if text is None:
                return args, f"ERROR: no such file or line range: {path}:{start}-{end}"
            return args, f"{path}\n{text}"
        if name == "neighbors":
            cid = str(args["chunk_id"])
            try:
                index.get(cid)
            except KeyError:
                return args, f"ERROR: unknown chunk id {cid!r}; use an id shown in [brackets] by search"
            nbrs = index.graph.neighbors(cid, limit=20)
            return args, "\n".join(f"{rel}: {_loc(index, n)}" for n, rel in nbrs) or "No neighbors."
    except (KeyError, TypeError, ValueError) as e:
        return args, f"ERROR: bad arguments for {name} ({e})"
    return args, f"ERROR: unknown tool {name!r}; use search, read or neighbors"


def is_not_found(text: str) -> bool:
    return text.strip().rstrip(".").upper() == "NOT FOUND"


def answer(question: str, index: RepoIndex, client, max_steps: int = 6, mode: str = "hybrid+graph") -> Answer:
    messages: list[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    trace: list[Step] = []
    totals = [0, 0, 0.0]

    def call(tools):
        r = client.chat(messages, tools)
        totals[0] += r.prompt_tokens
        totals[1] += r.completion_tokens
        totals[2] += r.seconds
        return r

    final = None
    for _ in range(max_steps):
        r = call(TOOLS)
        if not r.tool_calls:
            final = r.content or ""
            break
        messages.append({"role": "assistant", "content": r.content, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in r.tool_calls]})
        for c in r.tool_calls:
            args, result = run_tool(c.name, c.arguments, index, mode)
            result = result[:MAX_TOOL_CHARS]
            trace.append(Step(c.name, args, result[:300]))
            messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
    if final is None:
        # Restate the evidence as plain text: a no-tools request whose history holds tool calls is rejected by
        # strict providers, and some models try to call a tool again anyway.
        evidence = "\n\n".join(f"{m['content']}" for m in messages if m["role"] == "tool")
        messages[:] = [messages[0], messages[1],
                       {"role": "user", "content": f"Evidence from the repository:\n\n{evidence}\n\n{FORCE_FINAL}"}]
        final = call(None).content or ""

    final = final.strip()
    return Answer(question, final, parse_citations(final), trace, not is_not_found(final), totals[0], totals[1],
                  totals[2])
