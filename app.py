"""Gradio demo: ask about a preloaded repo, get a cited answer, click a source to see the exact lines.

Indexes come from REPOLENS_INDEXES as `name=path;name=path`, else every index folder under demo_indexes/.
The LLM comes from REPOLENS_BASE_URL / _API_KEY / _MODEL. Without REPOLENS_API_KEY the demo runs in search
mode: it shows the best-matching code (hybrid search) instead of a written answer, so it needs no key.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr

from repolens.agent import answer
from repolens.citations import parse_citations
from repolens.cli import load_index
from repolens.llm import ChatClient
from repolens.verify import verify

SEARCH_MODE = "hybrid"  # the best retriever on the SWE-bench localization benchmark


def find_indexes(root) -> dict[str, str]:
    """Every sub-folder of `root` that holds a saved index, by folder name."""
    root = Path(root)
    if not root.is_dir():
        return {}
    return {d.name: str(d) for d in sorted(root.iterdir()) if (d / "meta.json").exists()}


def search_answer(idx, question: str, k: int = 8) -> tuple[str, list[str]]:
    """Search-only reply: the top matching functions and classes with their exact line ranges."""
    hits = idx.search(question, k=k, mode=SEARCH_MODE)
    if not hits:
        return "No matching code found.", []
    cites = [f"{h.chunk.path}:{h.chunk.start}-{h.chunk.end}" for h in hits]
    rows = [f"{i}. `{h.chunk.qualname}` in `{c}`" for i, (h, c) in enumerate(zip(hits, cites, strict=False), 1)]
    head = "**Best-matching code** (search mode; set `REPOLENS_API_KEY` for cited, checked answers)"
    return "\n".join([head, "", *rows]), cites


class Asker:
    """Answers one question: agent + claim checks, or search mode. Repeat questions come from a cache, and any LLM
    failure (a free-tier quota running out, say) falls back to search results instead of an error page."""

    def __init__(self, get_index, client_factory, judge_factory=None, cache_size: int = 256):
        self.get, self.client_factory = get_index, client_factory
        self.judge_factory = judge_factory or client_factory
        self.cache: dict = {}
        self.cache_size = cache_size

    def __call__(self, repo: str, question: str) -> tuple[str, list[str], str]:
        key = (repo, " ".join(question.lower().split()).rstrip("?"))
        if key in self.cache:
            return self.cache[key]
        idx = self.get(repo)
        client = self.client_factory()
        if client is None:
            body, cites = search_answer(idx, question)
            return body, cites, f"Search mode: `{SEARCH_MODE}`"
        try:
            a = answer(question, idx, client)
            if not a.found:
                body = "**Not found in this repo.**"
            else:
                verdicts = verify(a, idx, self.judge_factory())
                body = " ".join(v.claim.sentence + ("" if v.status == "supported" else " *(unverified)*")
                                for v in verdicts) or a.text
        except Exception as e:  # noqa: BLE001  a demo must degrade, not crash
            body, cites = search_answer(idx, question)
            return body, cites, f"The live agent is unavailable right now ({type(e).__name__}); showing search results."
        cites = [str(c) for c in a.citations]
        trace = "\n".join(f"{i}. `{s.tool}` {json.dumps(s.arguments)}" for i, s in enumerate(a.trace, 1))
        cost = f"\n\n{a.prompt_tokens + a.completion_tokens} tokens, {a.seconds:.1f}s"
        result = body, cites, (trace or "No tool calls.") + cost
        if len(self.cache) >= self.cache_size:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = result
        return result


def parse_indexes(spec: str) -> dict[str, str]:
    pairs = [p.split("=", 1) for p in spec.split(";") if "=" in p]
    return {k.strip(): v.strip() for k, v in pairs}


def build_app(index_dirs: dict[str, str], client_factory, judge_factory=None) -> gr.Blocks:
    cache: dict = {}

    def get(name):
        if name not in cache:
            cache[name] = load_index(index_dirs[name])
        return cache[name]

    def show(repo, cite):
        cs = parse_citations(cite or "")
        if not repo or not cs:
            return ""
        c = cs[0]
        return get(repo).read(c.path, c.start, c.end) or f"{c} is not a valid location in this repo"

    asker = Asker(get, client_factory, judge_factory)

    def ask(repo, question):
        if not repo or not (question or "").strip():
            return "Pick a repo and type a question.", gr.update(choices=[], value=None), "", ""
        body, cites, trace = asker(repo, question)
        first = cites[0] if cites else None
        return body, gr.update(choices=cites, value=first), show(repo, first), trace

    with gr.Blocks(title="RepoLens") as demo:
        gr.Markdown("# RepoLens\nAsk about a Python repo. Every claim cites `file:line` and is checked against the code.")
        with gr.Row():
            repo = gr.Dropdown(list(index_dirs), value=next(iter(index_dirs), None), label="Repository")
            question = gr.Textbox(label="Question", placeholder="Where are hard negatives mined?", scale=3)
        go = gr.Button("Ask", variant="primary")
        out = gr.Markdown()
        sources = gr.Dropdown([], label="Sources (pick one to see the lines)")
        code = gr.Code(language="python", label="Cited lines")
        with gr.Accordion("Trace", open=False):
            trace = gr.Markdown()
        gr.Examples(["Where are hard negatives mined?", "How is recall@k computed?",
                     "How does hybrid search fuse BM25 and dense rankings?"], question)
        go.click(ask, [repo, question], [out, sources, code, trace], api_name="ask")
        question.submit(ask, [repo, question], [out, sources, code, trace], api_name="ask_submit")
        sources.change(show, [repo, sources], code)
    return demo.queue(default_concurrency_limit=8)


INDEXES = parse_indexes(os.environ.get("REPOLENS_INDEXES", "")) or find_indexes(Path(__file__).parent / "demo_indexes")
if os.environ.get("REPOLENS_API_KEY"):
    # The judge can run on a different model, so answering and checking draw on separate free-tier quotas.
    judge_model = os.environ.get("REPOLENS_JUDGE_MODEL")
    demo = build_app(INDEXES, lambda: ChatClient(), (lambda: ChatClient(model=judge_model)) if judge_model else None)
else:
    demo = build_app(INDEXES, lambda: None)

if __name__ == "__main__":
    demo.launch()
