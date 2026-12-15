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


def parse_indexes(spec: str) -> dict[str, str]:
    pairs = [p.split("=", 1) for p in spec.split(";") if "=" in p]
    return {k.strip(): v.strip() for k, v in pairs}


def build_app(index_dirs: dict[str, str], client_factory) -> gr.Blocks:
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

    def ask(repo, question):
        if not repo or not (question or "").strip():
            return "Pick a repo and type a question.", gr.update(choices=[], value=None), "", ""
        idx = get(repo)
        client = client_factory()
        if client is None:
            body, cites = search_answer(idx, question)
            first = cites[0] if cites else None
            return body, gr.update(choices=cites, value=first), show(repo, first), f"Search mode: `{SEARCH_MODE}`"
        a = answer(question, idx, client)
        if not a.found:
            body = "**Not found in this repo.**"
        else:
            verdicts = verify(a, idx, client)
            body = " ".join(v.claim.sentence + ("" if v.status == "supported" else " *(unverified)*")
                            for v in verdicts) or a.text
        cites = [str(c) for c in a.citations]
        trace = "\n".join(f"{i}. `{s.tool}` {json.dumps(s.arguments)}" for i, s in enumerate(a.trace, 1))
        cost = f"\n\n{a.prompt_tokens + a.completion_tokens} tokens, {a.seconds:.1f}s"
        first = cites[0] if cites else None
        return body, gr.update(choices=cites, value=first), show(repo, first), (trace or "No tool calls.") + cost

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
demo = build_app(INDEXES, (lambda: ChatClient()) if os.environ.get("REPOLENS_API_KEY") else (lambda: None))

if __name__ == "__main__":
    demo.launch()
