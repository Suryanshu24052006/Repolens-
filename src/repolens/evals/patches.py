"""Ground truth from a unified diff: which original lines a fix touched."""
from __future__ import annotations

import re

from ..chunking import Chunk

_HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@")


def _merge(lines: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for n in sorted(set(lines)):
        if out and n == out[-1][1] + 1:
            out[-1] = (out[-1][0], n)
        else:
            out.append((n, n))
    return out


def changed_ranges(patch: str) -> dict[str, list[tuple[int, int]]]:
    """Original-side line ranges per file: removed lines, plus the line a pure insertion goes before."""
    changed: dict[str, list[int]] = {}
    path = None
    orig = 0
    last = " "
    for line in patch.splitlines():
        if line.startswith("--- "):
            src = line[4:].split("\t")[0].strip()
            path = None if src == "/dev/null" else src.removeprefix("a/")
            continue
        if line.startswith("+++ ") or path is None:
            continue
        m = _HUNK.match(line)
        if m:
            orig, last = int(m.group(1)), " "
            continue
        if line.startswith("-"):
            changed.setdefault(path, []).append(orig)
            orig += 1
            last = "-"
        elif line.startswith("+"):
            if last == " ":  # insertion not replacing anything: mark the line it is inserted before
                changed.setdefault(path, []).append(max(orig, 1))
            last = "+" if last == " " else last
        elif line.startswith(" ") or line == "":
            orig += 1
            last = " "
    return {p: _merge(ls) for p, ls in changed.items() if ls}


def gold_for(chunks: list[Chunk], ranges: dict[str, list[tuple[int, int]]]) -> tuple[set[str], set[str]]:
    """(gold files, gold chunk ids): chunks whose lines overlap any changed range."""
    ids = {c.id for c in chunks for s, e in ranges.get(c.path, []) if c.start <= e and s <= c.end}
    return set(ranges), ids
