"""Answering benchmark: hand-written questions with gold `file:line` ranges, run per model and system.

Systems: agent (tools + graph), hybrid-single (plain RAG: top 8 chunks, one call), longctx (whole repo in
the prompt; small repos only). Usage:
  repolens eval answer --models m1,m2 --systems agent,hybrid-single,longctx --out results/answering.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..agent import SYSTEM, Answer, answer, is_not_found
from ..citations import overlaps, parse_citations
from ..index import RepoIndex
from ..metrics import paired_randomization_test
from ..verify import supported_rate, verify
from .analysis import bootstrap_ci

SINGLE_SYSTEM = SYSTEM.split("Tools:")[0] + SYSTEM[SYSTEM.index("Answer in at most"):]
COLUMNS = ("citation_hit", "supported_rate", "correct_not_found", "tokens", "seconds")


def _one_call(question: str, context: str, client) -> Answer:
    messages = [{"role": "system", "content": SINGLE_SYSTEM},
                {"role": "user", "content": f"Code:\n{context}\n\nQuestion: {question}"}]
    r = client.chat(messages, None)
    text = (r.content or "").strip()
    return Answer(question, text, parse_citations(text), [], not is_not_found(text), r.prompt_tokens,
                  r.completion_tokens, r.seconds)


def _numbered(path: str, lines: list[str], start: int = 1, end: int | None = None) -> str:
    end = len(lines) if end is None else end
    return f"### {path}\n" + "\n".join(f"{n}: {lines[n - 1]}" for n in range(start, end + 1))


def hybrid_single_answer(question: str, index: RepoIndex, client, k: int = 8) -> Answer:
    hits = index.search(question, k=k, mode="hybrid")
    context = "\n\n".join(_numbered(h.chunk.path, index.file_lines[h.chunk.path], h.chunk.start, h.chunk.end)
                          for h in hits)
    return _one_call(question, context, client)


def long_context_answer(question: str, index: RepoIndex, client, max_chars: int = 400_000) -> Answer | None:
    context = "\n\n".join(_numbered(p, index.file_lines[p]) for p in index.files)
    if len(context) > max_chars:
        return None
    return _one_call(question, context, client)


def claim_support(verdicts, a: Answer, q: dict) -> float | None:
    """Share of claims supported, on answerable questions only.

    "NOT FOUND" makes no claims: on an answerable question it is a wrong answer (0), and on an unanswerable one
    it is already scored by `correct_not_found`, so counting it here would reward the same reply twice.
    """
    if not q["answerable"]:
        return None
    return supported_rate(verdicts, a) if a.found else 0.0


def score_answer(a: Answer, verdicts, q: dict, index: RepoIndex | None = None) -> dict:
    """Per-question scores; with an index, citations to lines that don't exist never count as a hit."""
    cites = [c for c in a.citations if index is None or index.valid_range(c.path, c.start, c.end)]
    if q["answerable"]:
        hit = any(overlaps(c, g["path"], g["start"], g["end"]) for c in cites for g in q["gold"])
        not_found_ok = None
    else:
        hit = not a.found
        not_found_ok = 1.0 if not a.found else 0.0
    return {"citation_hit": float(hit), "supported_rate": claim_support(verdicts, a, q),
            "correct_not_found": not_found_ok, "prompt_tokens": a.prompt_tokens,
            "completion_tokens": a.completion_tokens, "seconds": a.seconds, "answer": a.text,
            "claims": [{"sentence": v.claim.sentence,
                        "citations": [f"{c.path}:{c.start}-{c.end}" for c in v.claim.citations],
                        "status": v.status} for v in verdicts]}


class DailyLimitReached(RuntimeError):
    """The provider's per-day quota is used up; stop so the run resumes later instead of recording errors."""


def _is_daily_limit(e: Exception) -> bool:
    text = str(e).lower()
    return "per day" in text or "(rpd)" in text or "(tpd)" in text


def run_answering(questions: list[dict], models: list[str], systems: list[str], judge, client_for, index_for,
                  on_row=None, skip: set | None = None) -> list[dict]:
    rows, skip = [], skip or set()
    for model in models:
        client = client_for(model)
        for q in questions:
            todo = [s for s in systems if (q["id"], model, s) not in skip]
            if not todo:
                continue
            idx = index_for(q["repo"], q["commit"])
            for system in todo:
                row = {"id": q["id"], "model": model, "system": system}
                try:
                    if system == "agent":
                        a = answer(q["question"], idx, client)
                    elif system == "hybrid-single":
                        a = hybrid_single_answer(q["question"], idx, client)
                    else:
                        a = long_context_answer(q["question"], idx, client)
                        if a is None:
                            continue
                    row.update(score_answer(a, verify(a, idx, judge), q, idx))
                except Exception as e:  # one API error (rate limit, context overflow) must not lose the run
                    if _is_daily_limit(e):
                        raise DailyLimitReached(str(e)) from e
                    row["error"] = f"{type(e).__name__}: {e}"
                rows.append(row)
                if on_row:
                    on_row(row)
            print(f"{model}: {q['id']}", flush=True)
    return rows


def _mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def rescore(rows: list[dict], questions: list[dict]) -> list[dict]:
    """Apply `claim_support` to rows saved before it existed (they stored 1.0 for every "NOT FOUND").

    Such a reply cites nothing, so it is recognised on an answerable question by support 1.0 with no citation hit
    and at most a few completion tokens.
    """
    answerable = {q["id"]: q["answerable"] for q in questions}
    out = []
    for r in rows:
        if "error" not in r:
            if not answerable[r["id"]]:
                r = {**r, "supported_rate": None}
            elif r["supported_rate"] == 1.0 and not r["citation_hit"] and r["completion_tokens"] <= 5:
                r = {**r, "supported_rate": 0.0}
        out.append(r)
    return out


def compare_systems(rows: list[dict], model: str, metric: str) -> dict | None:
    """Paired agent minus hybrid-single difference on the questions where both have this metric."""
    by = {s: {r["id"]: r[metric] for r in rows if "error" not in r and r["model"] == model and r["system"] == s
              and r[metric] is not None} for s in ("hybrid-single", "agent")}
    ids = sorted(set(by["hybrid-single"]) & set(by["agent"]))
    if not ids:
        return None
    a, b = [by["hybrid-single"][i] for i in ids], [by["agent"][i] for i in ids]
    d = [y - x for x, y in zip(a, b, strict=True)]
    return {"n": len(ids), "delta": sum(d) / len(d), "ci": bootstrap_ci(d), "p": paired_randomization_test(a, b),
            "wins": sum(x > 0 for x in d), "losses": sum(x < 0 for x in d)}


def write_report(rows: list[dict], out_md: Path, judge_model: str, prices: dict | None = None) -> str:
    lines = [f"Answering benchmark. Judge model: {judge_model}.", "",
             "| Model | System | n | Citation hit | Supported claims | Correct NOT FOUND | Tokens | Seconds | Cost (USD) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    errors = sum("error" in r for r in rows)
    rows = [r for r in rows if "error" not in r]
    groups = list(dict.fromkeys((r["model"], r["system"]) for r in rows))
    for model, system in groups:
        g = [r for r in rows if r["model"] == model and r["system"] == system]
        tokens = _mean([r["prompt_tokens"] + r["completion_tokens"] for r in g])
        cost = ""
        if prices and model in prices:
            pin, pout = prices[model]
            cost = f"{_mean([(r['prompt_tokens'] * pin + r['completion_tokens'] * pout) / 1e6 for r in g]):.5f}"
        lines.append(f"| {model} | {system} | {len(g)} | {100 * _mean([r['citation_hit'] for r in g]):.1f} | "
                     f"{100 * _mean([r['supported_rate'] for r in g]):.1f} | "
                     f"{100 * _mean([r['correct_not_found'] for r in g]):.1f} | {tokens:.0f} | "
                     f"{_mean([r['seconds'] for r in g]):.1f} | {cost} |")
    lines.append("")
    for model in dict.fromkeys(r["model"] for r in rows):
        for metric, label in (("supported_rate", "supported claims"), ("citation_hit", "citation hit")):
            if c := compare_systems(rows, model, metric):
                lines.append(f"- {model}: agent vs hybrid-single, {label}: {100 * c['delta']:+.1f} points, 95% CI "
                             f"[{100 * c['ci'][0]:+.1f}, {100 * c['ci'][1]:+.1f}], p = {c['p']:.4f}, "
                             f"{c['wins']} wins / {c['losses']} losses (n = {c['n']})")
    if errors:
        lines.append(f"- {errors} errors (rows skipped; see the jsonl)")
    text = "\n".join(lines) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(text)
    return text


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="repolens eval answer")
    p.add_argument("--questions", default="data/questions.jsonl")
    p.add_argument("--rescore", metavar="JSONL", help="rebuild --out from saved rows with current scoring; no LLM calls")
    p.add_argument("--models", help="comma-separated model names on the same endpoint")
    p.add_argument("--systems", default="agent,hybrid-single,longctx")
    p.add_argument("--judge", help="judge model (default: the first model)")
    p.add_argument("--prices", help="JSON file: {model: [usd_per_M_input, usd_per_M_output]}")
    p.add_argument("--base-url")
    p.add_argument("--out", default="results/answering.md")
    p.add_argument("--cache", default=str(Path.home() / ".cache" / "repolens" / "answer"))
    p.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--fresh", action="store_true", help="discard earlier rows instead of resuming")
    args = p.parse_args(argv)
    if args.rescore:
        questions = [json.loads(l) for l in Path(args.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
        saved = [json.loads(l) for l in Path(args.rescore).read_text(encoding="utf-8").splitlines() if l.strip()]
        print(write_report(rescore(saved, questions), Path(args.out), args.judge or "unknown"))
        return 0
    if not args.models:
        p.error("--models is required unless --rescore is given")

    from ..cli import load_encoder, query_prefix_for
    from ..llm import ChatClient
    from .localize import checkout_index

    questions = [json.loads(l) for l in Path(args.questions).read_text().splitlines() if l.strip()]
    models = args.models.split(",")
    judge_model = args.judge or models[0]
    encoder = load_encoder(args.embed_model)
    indexes: dict = {}

    def index_for(repo, commit):
        if (repo, commit) not in indexes:
            indexes[repo, commit] = checkout_index(repo, commit, Path(args.cache), encoder,
                                                   query_prefix_for(args.embed_model), args.embed_model)
        return indexes[repo, commit]

    prices = json.loads(Path(args.prices).read_text()) if args.prices else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    jsonl = out.with_suffix(".jsonl")
    done = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if jsonl.exists() and not args.fresh else []
    done = [r for r in done if "error" not in r]  # failed rows are retried
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in done), encoding="utf-8")
    skip = {(r["id"], r["model"], r["system"]) for r in done}
    status = 0
    with open(jsonl, "a", encoding="utf-8") as sink:
        try:
            run_answering(questions, models, args.systems.split(","),
                          ChatClient(model=judge_model, base_url=args.base_url),
                          lambda m: ChatClient(model=m, base_url=args.base_url), index_for,
                          on_row=lambda r: (sink.write(json.dumps(r) + "\n"), sink.flush()), skip=skip)
        except DailyLimitReached as e:
            print(f"Stopped: daily quota used up ({str(e)[:120]}). Rerun later; finished rows are kept.")
            status = 3
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(write_report(rows, out, judge_model, prices))
    return status
