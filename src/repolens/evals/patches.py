"""Ground truth from a unified diff: which original lines a fix touched."""
from __future__ import annotations

import re

from ..chunking import Chunk

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,(\d+))? @@")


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
    old_left = new_left = 0  # lines still to read in the current hunk
    for line in patch.splitlines():
        if old_left <= 0 and new_left <= 0:  # outside a hunk: headers
            if line.startswith("--- "):
                src = line[4:].split("\t")[0].strip()
                path = None if src == "/dev/null" else src.removeprefix("a/")
                continue
            m = _HUNK.match(line)
            if m and path is not None:
                orig, last = int(m.group(1)), " "
                old_left = int(m.group(2)) if m.group(2) is not None else 1
                new_left = int(m.group(3)) if m.group(3) is not None else 1
            continue
        if line.startswith("\\"):  # "\ No newline at end of file"
            continue
        if line.startswith("-"):
            old_left -= 1
            changed.setdefault(path, []).append(orig)
            orig += 1
            last = "-"
        elif line.startswith("+"):
            new_left -= 1
            if last == " ":  # insertion not replacing anything: mark the line it is inserted before
                changed.setdefault(path, []).append(max(orig, 1))
            last = "+" if last == " " else last
        elif line.startswith(" ") or line == "":
            old_left -= 1
            new_left -= 1
            orig += 1
            last = " "
    return {p: _merge(ls) for p, ls in changed.items() if ls}


def gold_for(chunks: list[Chunk], ranges: dict[str, list[tuple[int, int]]]) -> tuple[set[str], set[str]]:
    """(gold files, gold chunk ids): chunks whose lines overlap any changed range."""
    ids = {c.id for c in chunks for s, e in ranges.get(c.path, []) if c.start <= e and s <= c.end}
    return set(ranges), ids
