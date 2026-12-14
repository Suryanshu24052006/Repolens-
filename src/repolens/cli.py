"""Command line: `repolens index`, `repolens ask`, `repolens eval`."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from .agent import answer
from .index import RepoIndex
from .llm import ChatClient
from .verify import split_claims, verify

CACHE = Path.home() / ".cache" / "repolens"
DEFAULT_EMBED = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_encoder(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def query_prefix_for(name: str) -> str:
    return BGE_QUERY_PREFIX if "bge" in name.lower() else ""


def is_url(s: str) -> bool:
    return s.startswith(("https://", "http://", "git@"))


def repo_name(s: str) -> str:
    parts = s.rstrip("/").removesuffix(".git").replace(":", "/").split("/")
    return f"{parts[-2]}__{parts[-1]}" if is_url(s) and len(parts) >= 2 else Path(s).resolve().name


def fetch(url: str) -> Path:
    dest = CACHE / "repos" / repo_name(url)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)
    return dest


def cmd_index(args) -> int:
    root = fetch(args.repo) if is_url(args.repo) else Path(args.repo)
    out = Path(args.out) if args.out else CACHE / "index" / repo_name(args.repo)
    encoder = None if args.no_dense else load_encoder(args.embed_model)
    idx = RepoIndex.build(root, encoder, query_prefix_for(args.embed_model))
    idx.encoder_name = None if args.no_dense else args.embed_model
    idx.save(out)
    print(f"Indexed {len(idx.chunks)} chunks from {len(idx.files)} files -> {out}")
    return 0


def load_index(folder: str, no_dense: bool = False) -> RepoIndex:
    meta = json.loads((Path(folder) / "meta.json").read_text())
    encoder = None
    if meta.get("has_dense") and meta.get("encoder") and not no_dense:
        try:
            encoder = load_encoder(meta["encoder"])
        except ImportError:
            print("sentence-transformers not installed; using keyword search only", file=sys.stderr)
    return RepoIndex.load(folder, encoder)


def render(a, verdicts, show_trace: bool = True) -> str:
    if not a.found:
        body = "Not found in this repo."
    elif verdicts:
        body = " ".join(v.claim.sentence + ("" if v.status == "supported" else " [unverified]") for v in verdicts)
    else:
        body = a.text
    lines = [body]
    if a.citations:
        lines += ["", "Sources:"] + [f"  {c}" for c in a.citations]
    if show_trace and a.trace:
        lines += ["", "Trace:"] + [f"  {s.tool} {json.dumps(s.arguments)}" for s in a.trace]
    return "\n".join(lines)


def cmd_ask(args) -> int:
    idx = load_index(args.index, args.no_dense)
    client = ChatClient(model=args.model, base_url=args.base_url)
    judge = ChatClient(model=args.judge_model, base_url=args.base_url) if args.judge_model else client
    a = answer(args.question, idx, client, max_steps=args.max_steps)
    verdicts = [] if args.no_verify else verify(a, idx, judge)
    if args.json:
        print(json.dumps({"answer": asdict(a), "verdicts": [
            {"sentence": v.claim.sentence, "status": v.status, "citations": [str(c) for c in v.claim.citations]}
            for v in verdicts]}, indent=2))
    else:
        print(render(a, verdicts))
    return 0


def cmd_eval(args) -> int:
    if args.which == "localize":
        from .evals.localize import main as run
    else:
        from .evals.answer import main as run
    return run(args.rest)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="repolens", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("index", help="index a local folder or a git URL")
    i.add_argument("repo")
    i.add_argument("--out")
    i.add_argument("--no-dense", action="store_true", help="keyword search only (no embedding model)")
    i.add_argument("--embed-model", default=DEFAULT_EMBED)
    i.set_defaults(func=cmd_index)

    a = sub.add_parser("ask", help="ask a question about an indexed repo")
    a.add_argument("question")
    a.add_argument("--index", required=True)
    a.add_argument("--model")
    a.add_argument("--judge-model")
    a.add_argument("--base-url")
    a.add_argument("--max-steps", type=int, default=6)
    a.add_argument("--no-verify", action="store_true")
    a.add_argument("--no-dense", action="store_true")
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_ask)

    e = sub.add_parser("eval", help="run a benchmark: localize or answer")
    e.add_argument("which", choices=["localize", "answer"])
    e.add_argument("rest", nargs=argparse.REMAINDER)
    e.set_defaults(func=cmd_eval)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
