"""Split Python files into chunks (module header, class header, function, method) with exact line ranges.

Line numbers are 1-based and inclusive. Nested functions stay inside their parent's chunk.
"""
from __future__ import annotations

import ast
import logging
import os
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


def chunk_file(path: str, source: str) -> list[Chunk]:
    """Chunks of one file; raises SyntaxError if it does not parse."""
    tree = ast.parse(source)
    lines = source.splitlines()
    chunks: list[Chunk] = []
    defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]

    header_end = _start(defs[0]) - 1 if defs else len(lines)
    if header_end >= 1 and any(l.strip() for l in lines[:header_end]):
        chunks.append(_make(path, "<module>", "module", 1, header_end, lines))

    for node in defs:
        if isinstance(node, ast.ClassDef):
            methods = [m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            cls_end = _start(methods[0]) - 1 if methods else node.end_lineno
            chunks.append(_make(path, node.name, "class", _start(node), cls_end, lines))
            for m in methods:
                chunks.append(_make(path, f"{node.name}.{m.name}", "method", _start(m), m.end_lineno, lines))
        else:
            chunks.append(_make(path, node.name, "function", _start(node), node.end_lineno, lines))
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
    rel = full.name
    if full.stat().st_size > MAX_FILE_BYTES:
        log.warning("skipping %s: larger than %d bytes", full, MAX_FILE_BYTES)
        return None
    try:
        return full.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        log.warning("skipping %s: not UTF-8", rel)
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
        except (SyntaxError, ValueError) as e:  # ValueError: null bytes in source
            log.warning("skipping %s: does not parse (%s)", rel, e)
    return chunks
