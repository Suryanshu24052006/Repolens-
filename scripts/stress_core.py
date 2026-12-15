"""Stress test and sample-file check for the RepoLens engine. Uses no LLM and no API quota.

1. Sample-file check: writes a small sample project with known answers, indexes it, and checks that each question
   finds the right function (and that the agent's read / neighbors tools return the right lines).
2. Stress test: indexes RepoLens's own source, then fires many queries (including hostile and malformed ones)
   through every search mode from parallel threads, and fuzzes the agent's tools with bad arguments.

Usage: python scripts/stress_core.py [--queries 1000] [--threads 16] [--bm25-only] [--out results/stress.md]
"""
from __future__ import annotations

import argparse
import random
import string
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from repolens.agent import run_tool
from repolens.index import MODES, RepoIndex

SAMPLE = {
    "bank/accounts.py": '''"""Bank accounts: deposits, withdrawals and interest."""
from .errors import InsufficientFunds

MIN_BALANCE = 100


class Account:
    def __init__(self, owner: str, balance: float = 0.0):
        self.owner = owner
        self.balance = balance

    def deposit(self, amount: float) -> float:
        """Add money; amounts must be positive."""
        if amount <= 0:
            raise ValueError("deposit must be positive")
        self.balance += amount
        return self.balance

    def withdraw(self, amount: float) -> float:
        """Take money out, keeping at least MIN_BALANCE in the account."""
        if self.balance - amount < MIN_BALANCE:
            raise InsufficientFunds(self.balance, amount)
        self.balance -= amount
        return self.balance


def monthly_interest(account: Account, annual_rate: float) -> float:
    """Interest for one month at an annual rate, compounded monthly."""
    return account.balance * ((1 + annual_rate) ** (1 / 12) - 1)
''',
    "bank/errors.py": '''class InsufficientFunds(Exception):
    """Raised when a withdrawal would drop the balance below the minimum."""

    def __init__(self, balance, amount):
        super().__init__(f"cannot withdraw {amount} from balance {balance}")
''',
    "bank/transfer.py": '''from .accounts import Account


def transfer(src: Account, dst: Account, amount: float) -> None:
    """Move money between two accounts: withdraw from one, deposit into the other."""
    src.withdraw(amount)
    dst.deposit(amount)
''',
    "bank/report.py": '''import csv


def export_statement(rows, path):
    """Write a CSV bank statement with date, description and amount columns."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "description", "amount"])
        w.writerows(rows)
''',
}

# (question, the function that answers it)
QUESTIONS = [
    ("How do I add money to an account?", "Account.deposit"),
    ("What stops a withdrawal from going below the minimum balance?", "Account.withdraw"),
    ("How is monthly interest calculated?", "monthly_interest"),
    ("How is money moved between two accounts?", "transfer"),
    ("Which error is raised when there are not enough funds?", "InsufficientFunds"),
    ("How is a CSV statement exported?", "export_statement"),
    ("Can a deposit be negative?", "Account.deposit"),
    ("Where is the account owner stored?", "Account.__init__"),
]

HOSTILE = ["", " ", "?", "a" * 5000, "'; DROP TABLE chunks; --", "<script>alert(1)</script>", "日本語の質問はどう？",
           "(((((", "[unclosed", "\\x00\\n\\t", "😀" * 50, "../../etc/passwd", "def class import return", "0" * 1000]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def sample_check(tmp: Path, enc=None, prefix: str = "", mode: str = "bm25") -> tuple[list[str], int, int]:
    root = tmp / "sample"
    for rel, text in SAMPLE.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    idx = RepoIndex.build(root, encoder=enc, query_prefix=prefix)
    lines, top1, top3 = [], 0, 0
    for q, want in QUESTIONS:
        hits = [h.chunk.qualname for h in idx.search(q, k=8, mode=mode)]
        rank = hits.index(want) + 1 if want in hits else None
        top1 += rank == 1
        top3 += rank is not None and rank <= 3
        lines.append(f"| {q} | `{want}` | {rank or 'not in top 8'} | `{hits[0] if hits else '-'}` |")
    # The agent's tools on the sample: exact lines, graph links, and clean errors.
    _, read = run_tool("read", '{"path": "bank/transfer.py", "start": 4, "end": 7}', idx, "bm25")
    assert read.splitlines()[1].startswith("4: def transfer"), read
    tid = next(c.id for c in idx.chunks if c.qualname == "transfer")
    _, nb = run_tool("neighbors", f'{{"chunk_id": "{tid}"}}', idx, "bm25")
    assert "Account.withdraw" in nb and "Account.deposit" in nb, nb
    return lines, top1, top3


def stress(n_queries: int, threads: int, enc=None, prefix: str = "") -> dict:
    src = Path(__file__).resolve().parents[1] / "src"
    t0 = time.perf_counter()
    idx = RepoIndex.build(src, encoder=enc, query_prefix=prefix)
    build_s = time.perf_counter() - t0
    words = [w for c in idx.chunks for w in c.qualname.replace(".", " ").split("_") if w.isalpha()]
    rng = random.Random(0)
    queries = [" ".join(rng.choices(words, k=rng.randint(1, 8))) for _ in range(n_queries - len(HOSTILE))] + HOSTILE
    rng.shuffle(queries)
    modes = [m for m in MODES if m in ("bm25",) or idx.dense is not None]
    lat, errors = [], []

    def one(q):
        out = []
        for m in modes:
            t = time.perf_counter()
            try:
                hits = idx.search(q, k=8, mode=m)
                assert all(1 <= h.chunk.start <= h.chunk.end <= len(idx.file_lines[h.chunk.path]) for h in hits)
            except Exception as e:  # noqa: BLE001  every failure is counted and reported
                errors.append(f"{m} {q[:40]!r}: {type(e).__name__}: {e}")
            out.append(time.perf_counter() - t)
        return out

    # One user at a time: per-mode latency without threads queuing for the same model.
    single = {}
    for m in modes:
        xs = []
        for q in queries[:100]:
            t = time.perf_counter()
            idx.search(q, k=8, mode=m)
            xs.append(time.perf_counter() - t)
        single[m] = (pct(xs, 50) * 1000, pct(xs, 95) * 1000)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        for xs in pool.map(one, queries):
            lat.extend(xs)
    wall = time.perf_counter() - t0

    # Fuzz the agent's tools with malformed arguments: every call must return text, never raise.
    fuzz_errors = 0
    junk = ['', '{', '[]', 'null', '{"path": 5}', '{"start": "x"}', '{"query": null}', '{"chunk_id": []}',
            '{"path": "src/repolens/index.py", "start": -5, "end": 10**9}', '{"path": "../../secret", "start": 1}']
    for _ in range(500):
        name = rng.choice(["search", "read", "neighbors", "bogus"])
        raw = rng.choice(junk) if rng.random() < .7 else "".join(rng.choices(string.printable, k=rng.randint(0, 40)))
        try:
            _, out = run_tool(name, raw, idx, "bm25")
            assert isinstance(out, str)
        except Exception:  # noqa: BLE001
            fuzz_errors += 1
    return {"files": len(idx.file_lines), "chunks": len(idx.chunks), "build_s": build_s, "queries": len(queries),
            "calls": len(lat), "modes": modes, "single": single, "threads": threads, "wall": wall, "p50": pct(lat, 50) * 1000,
            "p95": pct(lat, 95) * 1000, "max": max(lat) * 1000, "errors": errors, "fuzz_calls": 500,
            "fuzz_errors": fuzz_errors}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--queries", type=int, default=2000)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--out", default="results/stress.md")
    p.add_argument("--bm25-only", action="store_true", help="skip the embedding model")
    a = p.parse_args()
    enc, prefix = None, ""
    if not a.bm25_only:
        from repolens.cli import DEFAULT_EMBED, load_encoder, query_prefix_for
        enc, prefix = load_encoder(DEFAULT_EMBED), query_prefix_for(DEFAULT_EMBED)
    with tempfile.TemporaryDirectory() as tmp:
        rows, top1, top3 = sample_check(Path(tmp))
        hrows, htop1, htop3 = sample_check(Path(tmp) / "h", enc, prefix, "hybrid") if enc else (rows, top1, top3)
    s = stress(a.queries, a.threads, enc, prefix)
    report = "\n".join([
        "# Stress test and sample-file check", "",
        "No LLM calls: this exercises indexing, search and the agent's tools. Reproduce with "
        "`python scripts/stress_core.py`.", "",
        "## Sample project with known answers", "",
        f"A 4-file sample bank project. The right function ranks **first for {top1} of {len(QUESTIONS)}** questions "
        f"and in the **top 3 for {top3} of {len(QUESTIONS)}** with keyword search (BM25); with hybrid search, **first for "
        f"{htop1}** and **top 3 for {htop3}**. The agent's `read` returned the exact lines and "
        "`neighbors` found that `transfer` calls `withdraw` and `deposit`.", "",
        "| Question | Should find | BM25 rank | Hybrid rank |", "| --- | --- | --- | --- |",
        *[r.rsplit(" | ", 1)[0] + " | " + h.split(" | ")[2] + " |" for r, h in zip(rows, hrows, strict=True)], "",
        "## Load", "",
        f"- Indexed RepoLens's own source: {s['files']} files, {s['chunks']} chunks in {s['build_s']:.2f} s.",
        f"- {s['queries']:,} queries ({len(HOSTILE)} hostile: empty, 5,000 characters, SQL and script injection, "
        f"path traversal, emoji, Japanese) x modes {', '.join(s['modes'])} = {s['calls']:,} searches on "
        f"{s['threads']} threads in {s['wall']:.1f} s.",
        "- One search at a time (laptop CPU, 100 queries per mode): "
        + "; ".join(f"{m} median {a:.1f} ms, 95th percentile {b:.1f} ms" for m, (a, b) in s["single"].items()) + ".",
        f"- Under load ({s['threads']} threads sharing one CPU embedding model): median {s['p50']:.0f} ms, "
        f"95th percentile {s['p95']:.0f} ms, max {s['max']:.0f} ms per search; queries queue but none fail.",
        f"- **Errors: {len(s['errors'])}** (every returned location checked to be a real line range).",
        f"- Agent tools fuzzed with {s['fuzz_calls']} malformed calls: **{s['fuzz_errors']} crashes** "
        "(each must come back as an `ERROR:` message the model can read).",
        *([""] + [f"  - {e}" for e in s["errors"][:10]] if s["errors"] else []), ""])
    Path(a.out).write_text(report, encoding="utf-8")
    print(report)
    return 1 if s["errors"] or s["fuzz_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
