"""Gradio demo: ask about a preloaded repo, get a cited answer, click a source to see the exact lines.

Indexes come from REPOLENS_INDEXES as `name=path;name=path`; the LLM from REPOLENS_BASE_URL / _API_KEY / _MODEL.
"""
from __future__ import annotations

import json
import os

import gradio as gr

from repolens.agent import answer
from repolens.citations import parse_citations
from repolens.cli import load_index
from repolens.llm import ChatClient
from repolens.verify import verify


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
        go.click(ask, [repo, question], [out, sources, code, trace])
        question.submit(ask, [repo, question], [out, sources, code, trace])
        sources.change(show, [repo, sources], code)
    return demo


demo = build_app(parse_indexes(os.environ.get("REPOLENS_INDEXES", "")), lambda: ChatClient())

if __name__ == "__main__":
    demo.launch()
