"""Citations of the form `path/to/file.py:14-35` or `path/to/file.py:14` (1-based, inclusive)."""
from __future__ import annotations

import re
from dataclasses import dataclass

CITATION = re.compile(r"`?((?:[\w.-]+/)*[\w.-]+\.py):(\d+)(?:-(\d+))?`?")


@dataclass(frozen=True)
class Citation:
    path: str
    start: int
    end: int

    def __str__(self) -> str:
        return f"{self.path}:{self.start}" if self.start == self.end else f"{self.path}:{self.start}-{self.end}"


def parse_citations(text: str) -> list[Citation]:
    out: list[Citation] = []
    for m in CITATION.finditer(text):
        start = int(m.group(2))
        end = int(m.group(3)) if m.group(3) else start
        c = Citation(m.group(1).removeprefix("./"), min(start, end), max(start, end))
        if c not in out:
            out.append(c)
    return out


def overlaps(c: Citation, path: str, start: int, end: int) -> bool:
    return c.path == path and c.start <= end and start <= c.end
