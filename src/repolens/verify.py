"""Check each sentence of an answer against the lines it cites, using an LLM judge."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .agent import Answer
from .citations import Citation, parse_citations
from .index import RepoIndex

STATUSES = ("supported", "unsupported", "no_citation", "invalid_citation", "unknown")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_JSON = re.compile(r"\{.*?\}", re.S)

JUDGE_SYSTEM = """You check whether a claim about source code is supported by the code shown.
Supported means the shown lines alone justify the claim. Reply with JSON only: {"supported": true} or {"supported": false}"""


@dataclass
class Claim:
    sentence: str
    citations: list[Citation]


@dataclass
class Verdict:
    claim: Claim
    status: str


def split_claims(text: str) -> list[Claim]:
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()]
    return [Claim(s, parse_citations(s)) for s in sentences]


def _judge(claim: Claim, evidence: str, judge) -> str:
    messages = [{"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": f"Claim: {claim.sentence}\n\nCode:\n{evidence}"}]
    content = judge.chat(messages, None).content or ""
    m = _JSON.search(content)
    try:
        value = json.loads(m.group(0))["supported"] if m else None
    except (ValueError, KeyError, TypeError):
        value = None
    if isinstance(value, bool):
        return "supported" if value else "unsupported"
    return "unknown"


def verify(answer: Answer, index: RepoIndex, judge) -> list[Verdict]:
    if not answer.found:
        return []
    verdicts: list[Verdict] = []
    for claim in split_claims(answer.text):
        if not claim.citations:
            verdicts.append(Verdict(claim, "no_citation"))
            continue
        if not all(index.valid_range(c.path, c.start, c.end) for c in claim.citations):
            verdicts.append(Verdict(claim, "invalid_citation"))
            continue
        shown = [(c, index.read(c.path, c.start, c.end)) for c in claim.citations]
        evidence = "\n\n".join(f"{c.path}\n{text}" for c, text in shown)
        verdicts.append(Verdict(claim, _judge(claim, evidence, judge)))
    return verdicts


def supported_rate(verdicts: list[Verdict], answer: Answer | None = None) -> float:
    """Share of claims that are supported; a NOT FOUND answer makes no claims and counts as 1.0."""
    if not verdicts:
        return 1.0 if answer is not None and not answer.found else 0.0
    return sum(v.status == "supported" for v in verdicts) / len(verdicts)
