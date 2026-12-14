"""Split Python files into chunks (module header, class header, function, method) with exact line ranges.

Line numbers are 1-based and inclusive. Nested functions stay inside their parent's chunk.
"""
from __future__ import annotations

import ast
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

SKIP_DIRS = frozenset({".git", ".venv", "venv", "env", "site-packages", "node_modules", "build", "dist",
                       "__pycache__", ".tox", ".mypy_cache", ".pytest_cache", ".eggs"})
MAX_FILE_BYTES = 1_000_000


@dataclass(frozen=True)
class Chunk:
    id: str
    path: str
    qualname: str
    kind: str  # module | class | function | method
    start: int
    end: int
    text: str


def _start(node: ast.AST) -> int:
    decos = getattr(node, "decorator_list", None)
    return decos[0].lineno if decos else node.lineno


def _make(path: str, qualname: str, kind: str, start: int, end: int, lines: list[str]) -> Chunk:
    return Chunk(f"{path}::{qualname}", path, qualname, kind, start, end, "\n".join(lines[start - 1:end]))


_NEWLINE = re.compile(r"\r\n|\r|\n")


def split_lines(source: str) -> list[str]:
    """Lines exactly as `ast` numbers them (str.splitlines also breaks on form feeds and other separators)."""
    lines = _NEWLINE.split(source)
    return lines[:-1] if lines and lines[-1] == "" else lines


def chunk_file(path: str, source: str) -> list[Chunk]:
    """Chunks of one file; raises SyntaxError if it does not parse.

    Top-level code outside any def or class becomes module chunks: `<module>` for the header and
    `<module>@N` for later stretches. Repeated names (property setters, overloads) get `#2`, `#3`.
    """
    tree = ast.parse(source)
    lines = split_lines(source)
    defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    spans: list[tuple[str, str, int, int]] = []

    edges = [0] + [x for n in defs for x in (_start(n), n.end_lineno)] + [len(lines) + 1]
    for i in range(0, len(edges), 2):
        start, end = edges[i] + 1, edges[i + 1] - 1
        if start <= end and any(l.strip() for l in lines[start - 1:end]):
            spans.append(("<module>" if start == 1 else f"<module>@{start}", "module", start, end))

    for node in defs:
        if isinstance(node, ast.ClassDef):
            methods = [m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            cls_end = _start(methods[0]) - 1 if methods else node.end_lineno
            spans.append((node.name, "class", _start(node), cls_end))
            spans += [(f"{node.name}.{m.name}", "method", _start(m), m.end_lineno) for m in methods]
        else:
            spans.append((node.name, "function", _start(node), node.end_lineno))

    spans.sort(key=lambda s: s[2])
    seen: dict[str, int] = {}
    chunks: list[Chunk] = []
    for qualname, kind, start, end in spans:
        seen[qualname] = seen.get(qualname, 0) + 1
        if seen[qualname] > 1:
            qualname = f"{qualname}#{seen[qualname]}"
        chunks.append(_make(path, qualname, kind, start, end, lines))
    return chunks


def iter_python_files(root: str | Path):
    """Repo-relative paths (forward slashes) of .py files worth indexing."""
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info"))
        for name in sorted(filenames):
            if name.endswith(".py"):
                full = Path(dirpath) / name
                yield full.relative_to(root).as_posix(), full


def read_source(full: Path) -> str | None:
    """File text, or None (with a warning) when too large or not UTF-8."""
    try:
        if full.stat().st_size > MAX_FILE_BYTES:
            log.warning("skipping %s: larger than %d bytes", full, MAX_FILE_BYTES)
            return None
        return full.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        log.warning("skipping %s: not UTF-8", full)
    except OSError as e:
        log.warning("skipping %s: cannot read (%s)", full, e)
    return None


def chunk_repo(root: str | Path) -> list[Chunk]:
    """Chunks of every indexable file; files that fail to read or parse are skipped with a warning."""
    chunks: list[Chunk] = []
    for rel, full in iter_python_files(root):
        source = read_source(full)
        if source is None:
            continue
        try:
            chunks.extend(chunk_file(rel, source))
        except Exception as e:  # SyntaxError, ValueError (null bytes), RecursionError (deep nesting)
            log.warning("skipping %s: does not parse (%s)", rel, e)
    return chunks
