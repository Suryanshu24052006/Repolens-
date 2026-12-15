"""Import and call graph over chunks, built with `ast`.

Call resolution, in order: a name imported into the caller's module (or function); `self.x` inside a
class -> method x of that class; a definition in the same module; otherwise every definition in the
repo with that name, but only when there are at most 3 of them (more is too ambiguous to guess).
"""
from __future__ import annotations

import ast
from collections import defaultdict

from .chunking import Chunk

REVERSE = {"calls": "called_by", "imports": "imported_by", "defined_in": "contains"}
MAX_CANDIDATES = 3


def module_name(path: str) -> str:
    parts = path[:-3].split("/")
    if parts[0] == "src" and len(parts) > 1:
        parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _import_map(tree: ast.AST, module: str, is_package: bool) -> dict[str, str]:
    """Local name -> fully qualified dotted name, for every import statement in the tree."""
    out: dict[str, str] = {}
    pkg = module if is_package else module.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    out[a.asname] = a.name
                else:
                    out[a.name.split(".")[0]] = a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                anchor = pkg.split(".") if pkg else []
                anchor = anchor[:len(anchor) - (node.level - 1)] if node.level > 1 else anchor
                base = ".".join([*anchor, base] if base else anchor)
            for a in node.names:
                if a.name != "*":
                    out[a.asname or a.name] = f"{base}.{a.name}" if base else a.name
    return out


def _parse(text: str) -> ast.AST | None:
    """Parse a chunk; indented chunks (methods) are parsed inside `if 1:` so column-0 strings survive."""
    for candidate in (text, "if 1:\n" + text):
        try:
            return ast.parse(candidate)
        except SyntaxError:
            continue
        except Exception:  # RecursionError on pathological code
            return None
    return None


class CodeGraph:
    def __init__(self, adj: dict[str, list[tuple[str, str]]] | None = None):
        self.adj: dict[str, list[tuple[str, str]]] = adj or {}

    def _add(self, a: str, b: str, rel: str) -> None:
        if a == b:
            return
        for src, dst, r in ((a, b, rel), (b, a, REVERSE[rel])):
            lst = self.adj.setdefault(src, [])
            if (dst, r) not in lst:
                lst.append((dst, r))

    def neighbors(self, chunk_id: str, limit: int = 10) -> list[tuple[str, str]]:
        return list(self.adj.get(chunk_id, []))[:limit]

    def to_dict(self) -> dict:
        return {"adj": {k: [list(e) for e in v] for k, v in self.adj.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> CodeGraph:
        return cls({k: [tuple(e) for e in v] for k, v in d["adj"].items()})

    @classmethod
    def build(cls, chunks: list[Chunk]) -> CodeGraph:
        g = cls()
        by_id = {c.id: c for c in chunks}
        qual: dict[str, str] = {}  # dotted name -> chunk id (functions, classes, methods, modules)
        by_name: dict[str, list[str]] = defaultdict(list)  # short name -> top-level def ids
        by_path: dict[str, list[Chunk]] = defaultdict(list)
        for c in chunks:
            by_path[c.path].append(c)
            mod = module_name(c.path)
            if c.kind == "module":
                qual.setdefault(mod, c.id)
            else:
                qual[f"{mod}.{c.qualname}"] = c.id
                if c.kind in ("function", "class"):
                    by_name[c.qualname].append(c.id)

        for path, file_chunks in by_path.items():
            mod = module_name(path)
            is_pkg = path.endswith("__init__.py")
            module_chunks = [c for c in file_chunks if c.kind == "module"]
            header = module_chunks[0] if module_chunks else None
            imports: dict[str, str] = {}
            for mc in module_chunks:
                if tree := _parse(mc.text):
                    imports.update(_import_map(tree, mod, is_pkg))
            if header:
                for target in imports.values():
                    tgt_mod = target if target in qual and by_id[qual[target]].kind == "module" else target.rpartition(".")[0]
                    if tgt_mod in qual and by_id[qual[tgt_mod]].kind == "module":
                        g._add(header.id, qual[tgt_mod], "imports")

            for c in file_chunks:
                if c.kind == "module":
                    continue
                if c.kind == "method":
                    cls_id = f"{path}::{c.qualname.split('.')[0].split('#')[0]}"
                    if cls_id in by_id:
                        g._add(c.id, cls_id, "defined_in")
                elif header:
                    g._add(c.id, header.id, "defined_in")
                tree = _parse(c.text)
                if tree is None:
                    continue
                local = {**imports, **_import_map(tree, mod, is_pkg)}
                cls_name = c.qualname.split(".")[0] if c.kind == "method" else None
                types = cls._param_types(tree, local, mod, path, qual, by_id, by_name)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        for target in cls._resolve(node.func, local, mod, path, cls_name, qual, by_id, by_name, types):
                            g._add(c.id, target, "calls")
        return g

    @classmethod
    def _param_types(cls, tree, local, mod, path, qual, by_id, by_name) -> dict[str, Chunk]:
        """Parameters annotated with a class we can resolve (`src: Account` or `src: "Account"`) -> that class."""
        types = {}
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
                ann = a.annotation
                if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
                    try:
                        ann = ast.parse(ann.value, mode="eval").body
                    except SyntaxError:
                        continue
                if isinstance(ann, (ast.Name, ast.Attribute)):
                    hits = [by_id[t] for t in cls._resolve(ann, local, mod, path, None, qual, by_id, by_name)]
                    if len(hits) == 1 and hits[0].kind == "class":
                        types[a.arg] = hits[0]
        return types

    @staticmethod
    def _resolve(func, local, mod, path, cls_name, qual, by_id, by_name, types=None) -> list[str]:
        if isinstance(func, ast.Name):
            name = func.id
            if name in local:
                return [qual[local[name]]] if local[name] in qual else []
            if f"{mod}.{name}" in qual:
                return [qual[f"{mod}.{name}"]]
            cands = by_name.get(name, [])
            return list(cands) if len(cands) <= MAX_CANDIDATES else []
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            owner, attr = func.value.id, func.attr
            if owner == "self" and cls_name:
                cid = f"{path}::{cls_name}.{attr}"
                return [cid] if cid in by_id else []
            if types and owner in types:
                cid = f"{types[owner].path}::{types[owner].qualname}.{attr}"
                return [cid] if cid in by_id else []
            if owner in local and f"{local[owner]}.{attr}" in qual:
                return [qual[f"{local[owner]}.{attr}"]]
        return []
