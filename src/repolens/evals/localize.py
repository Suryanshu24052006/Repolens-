"""SWE-bench Lite localization: given a real GitHub issue, does each system find the code the fix changed?

Ground truth is the gold patch: the files it edits, and the chunks overlapping the lines it changes.
Usage: repolens eval localize --n 100 --systems bm25,dense,hybrid,hybrid+graph --out results/localization.md
Re-running the same command resumes: results already in the .jsonl are kept and skipped (--fresh starts over).
--shard I/N runs one part of the sample; --merge a.jsonl b.jsonl ... writes one report from several parts.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import subprocess
import tarfile
import tempfile
from pathlib import Path

import numpy as np

from ..agent import answer
from ..index import RepoIndex
from ..metrics import mrr_at_k, paired_randomization_test, recall_at_k
from .patches import changed_ranges, gold_for

DATASET = "princeton-nlp/SWE-bench_Lite"
METRICS = ("file_r@1", "file_r@5", "file_r@10", "chunk_r@10", "chunk_mrr@10")
COMPARISONS = (("bm25", "hybrid"), ("hybrid", "hybrid+graph"), ("hybrid+graph", "agent"))
AGENT_PROMPT = ("GitHub issue:\n{issue}\n\nWhich functions or classes in this repository would need to change "
                "to fix this issue? Name the most likely locations first and cite each one.")


def file_ranking(chunk_ids: list[str]) -> list[str]:
    out: list[str] = []
    for cid in chunk_ids:
        path = cid.split("::")[0]
        if path not in out:
            out.append(path)
    return out


def score_instance(ranked_chunks: list[str], gold_files: set[str], gold_chunks: set[str]) -> dict[str, float]:
    files = file_ranking(ranked_chunks)
    return {"file_r@1": recall_at_k(files, gold_files, 1), "file_r@5": recall_at_k(files, gold_files, 5),
            "file_r@10": recall_at_k(files, gold_files, 10), "chunk_r@10": recall_at_k(ranked_chunks, gold_chunks, 10),
            "chunk_mrr@10": mrr_at_k(ranked_chunks, gold_chunks, 10)}


def _git(*args: str, cwd: Path | None = None, capture: bool = False):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=capture)


def index_key(repo: str, commit: str, encoder_name: str | None) -> str:
    """Cache key: an index built without (or with another) embedding model is never reused by mistake."""
    enc = encoder_name.replace("/", "__") if encoder_name else "bm25"
    return f"{repo.replace('/', '__')}@{commit[:12]}+{enc}"


def checkout_index(repo: str, commit: str, cache: Path, encoder, prefix: str, encoder_name: str | None) -> RepoIndex:
    """Index of `repo` at `commit`, built once and cached; only .py files are extracted."""
    ix_dir = cache / "index" / index_key(repo, commit, encoder_name if encoder is not None else None)
    if (ix_dir / "meta.json").exists():
        return RepoIndex.load(ix_dir, encoder)
    mirror = cache / "repos" / repo.replace("/", "__")
    if not mirror.exists():
        mirror.parent.mkdir(parents=True, exist_ok=True)
        _git("clone", "--no-checkout", "--quiet", f"https://github.com/{repo}.git", str(mirror))
    tar = _git("archive", "--format=tar", commit, cwd=mirror, capture=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
            members = [m for m in tf.getmembers() if m.name.endswith(".py") and m.isfile()]
            try:
                tf.extractall(tmp, members=members, filter="data")
            except TypeError:  # Python < 3.11.4 has no extraction filters
                tf.extractall(tmp, members=members)
        idx = RepoIndex.build(tmp, encoder, prefix)
    idx.encoder_name = encoder_name
    idx.save(ix_dir)
    return idx


def agent_ranking(issue: str, idx: RepoIndex, client) -> list[str]:
    """Chunks in the order the agent cited them, then the order it read them."""
    a = answer(AGENT_PROMPT.format(issue=issue[:6000]), idx, client)
    spans = [(c.path, c.start, c.end) for c in a.citations]
    spans += [(s.arguments.get("path"), int(s.arguments.get("start", 0)), int(s.arguments.get("end", 0)))
              for s in a.trace if s.tool == "read" and not s.result_preview.startswith("ERROR")]
    out: list[str] = []
    for path, start, end in spans:
        for c in idx.chunks:
            if c.path == path and c.start <= end and start <= c.end and c.id not in out:
                out.append(c.id)
    return out


def run_localization(instances: list[dict], systems: list[str], cache: Path, encoder, client=None,
                     prefix: str = "", encoder_name: str | None = None, on_row=None,
                     skip: set[tuple[str, str]] | None = None) -> list[dict]:
    """Score each system on each instance; (instance_id, system) pairs in `skip` are already done."""
    rows, skip = [], skip or set()
    for n, inst in enumerate(instances, 1):
        todo = [s for s in systems if (inst["instance_id"], s) not in skip]
        if not todo:
            print(f"[{n}/{len(instances)}] {inst['instance_id']} (done earlier)", flush=True)
            continue
        idx = checkout_index(inst["repo"], inst["base_commit"], cache, encoder, prefix, encoder_name)
        gold_files, gold_chunks = gold_for(idx.chunks, changed_ranges(inst["patch"]))
        gold_files &= set(idx.files)
        for system in todo:
            row = {"instance_id": inst["instance_id"], "system": system}
            try:
                if system == "agent":
                    ranked = agent_ranking(inst["problem_statement"], idx, client)
                else:
                    ranked = [h.chunk.id for h in idx.search(inst["problem_statement"], k=50, mode=system)]
                row.update(score_instance(ranked, gold_files, gold_chunks))
            except Exception as e:  # one API error must not lose the whole run
                row["error"] = f"{type(e).__name__}: {e}"
            rows.append(row)
            if on_row:
                on_row(row)
        print(f"[{n}/{len(instances)}] {inst['instance_id']}", flush=True)
    return rows


def shard(items: list, i: int, n: int) -> list:
    """Part i of n: every n-th item starting at i, so parts are disjoint and similar in mix."""
    return items[i::n]


def parse_shard(text: str) -> tuple[int, int]:
    """'2/4' -> (2, 4); the index counts from 0."""
    try:
        i, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise ValueError(f"shard must look like I/N, got {text!r}") from None
    if not 0 <= i < n:
        raise ValueError(f"shard index must be in 0..{n - 1}, got {i}")
    return i, n


def load_rows(paths: list[Path]) -> list[dict]:
    """Rows from jsonl files (missing files are skipped), one per (instance, system): a success beats an error."""
    best: dict[tuple[str, str], dict] = {}
    for path in map(Path, paths):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["instance_id"], r["system"])
            if key not in best or "error" in best[key]:
                best[key] = r
    return list(best.values())


def rows_for(rows: list[dict], instances: list[dict]) -> list[dict]:
    """Only rows for these instances, so a resumed run never reports leftovers from another sample."""
    ids = {i["instance_id"] for i in instances}
    return [r for r in rows if r["instance_id"] in ids]


def done_pairs(rows: list[dict]) -> set[tuple[str, str]]:
    return {(r["instance_id"], r["system"]) for r in rows if "error" not in r}


def write_report(rows: list[dict], out_md: Path) -> str:
    errors = sum("error" in r for r in rows)
    rows = [r for r in rows if "error" not in r]
    systems = list(dict.fromkeys(r["system"] for r in rows))
    by = {s: {r["instance_id"]: r for r in rows if r["system"] == s} for s in systems}
    n = len(by[systems[0]]) if systems else 0
    lines = [f"Localization on {n} SWE-bench Lite instances (means x 100).", "",
             "| System | " + " | ".join(METRICS) + " |", "|" + " --- |" * (len(METRICS) + 1)]
    for s in systems:
        vals = by[s].values()
        lines.append(f"| {s} | " + " | ".join(f"{100 * np.mean([r[m] for r in vals]):.1f}" for m in METRICS) + " |")
    lines.append("")
    for a, b in COMPARISONS:
        if a in by and b in by:
            ids = sorted(set(by[a]) & set(by[b]))
            for m in ("file_r@5", "chunk_mrr@10"):
                p = paired_randomization_test([by[a][i][m] for i in ids], [by[b][i][m] for i in ids])
                lines.append(f"- {b} vs {a}, {m}: p = {p:.4f} ({len(ids)} paired instances)")
    if errors:
        lines.append(f"- {errors} errors (rows skipped; see the jsonl)")
    text = "\n".join(lines) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(text)
    return text


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="repolens eval localize")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--systems", default="bm25,dense,hybrid,hybrid+graph")
    p.add_argument("--out", default="results/localization.md")
    p.add_argument("--cache", default=str(Path.home() / ".cache" / "repolens" / "swebench"))
    p.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--model", help="LLM for the agent system")
    p.add_argument("--shard", default="0/1", help="run part I of N of the sample, e.g. 0/4 (counted from 0)")
    p.add_argument("--fresh", action="store_true", help="ignore rows already in the jsonl instead of resuming")
    p.add_argument("--merge", nargs="+", metavar="JSONL", help="only write the report from these jsonl files")
    args = p.parse_args(argv)
    out = Path(args.out)
    if args.merge:
        print(write_report(load_rows(args.merge), out))
        return 0
    shard_i, shard_n = parse_shard(args.shard)

    from datasets import load_dataset

    from ..cli import load_encoder, query_prefix_for
    from ..llm import ChatClient

    systems = args.systems.split(",")
    data = list(load_dataset(DATASET, split="test"))
    sample = random.Random(args.seed).sample(data, min(args.n, len(data)))
    mine = shard(sample, shard_i, shard_n)
    needs_dense = any(s in ("dense", "hybrid", "hybrid+graph", "agent") for s in systems)
    encoder = load_encoder(args.embed_model) if needs_dense else None
    client = ChatClient(model=args.model) if "agent" in systems else None
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "localization_instances.txt").write_text("\n".join(i["instance_id"] for i in sample) + "\n")
    jsonl = out.with_suffix(".jsonl")
    if args.fresh:
        jsonl.unlink(missing_ok=True)
    skip = done_pairs(rows_for(load_rows([jsonl]), mine))
    if skip:
        print(f"resuming: {len(skip)} (instance, system) results already in {jsonl}", flush=True)
    with open(jsonl, "a", encoding="utf-8") as sink:
        run_localization(mine, systems, Path(args.cache), encoder, client,
                         query_prefix_for(args.embed_model), args.embed_model if encoder else None,
                         on_row=lambda r: (sink.write(json.dumps(r) + "\n"), sink.flush()), skip=skip)
    print(write_report(rows_for(load_rows([jsonl]), mine), out))
    return 0
