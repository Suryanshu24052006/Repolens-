"""Load-test the running Gradio demo: many concurrent questions, report latency percentiles and errors.

Usage: python scripts/stress_demo.py http://127.0.0.1:7861 --requests 200 --concurrency 20
"""
from __future__ import annotations

import argparse
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from gradio_client import Client

QUESTIONS = [
    "Where are hard negatives mined?", "How is recall@k computed?", "How does training work?",
    "How does hybrid search fuse BM25 and dense rankings?", "How are citations parsed?",
    "Where is the call graph built?", "How is the index saved to disk?", "What does the agent do when it runs out of steps?",
    "", "   ", "x" * 5000, "'; DROP TABLE users; --", "日本語の質問", "def f(): return 1",
]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--requests", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=20)
    args = p.parse_args()

    for _ in range(60):  # wait for the server
        try:
            client = Client(args.url, verbose=False)
            break
        except Exception:
            time.sleep(2)
    else:
        raise SystemExit(f"no server at {args.url}")
    repos = ["finseek", "repolens"]

    def one(i: int):
        q, repo = random.Random(i).choice(QUESTIONS), repos[i % len(repos)]
        t = time.perf_counter()
        try:
            out = Client(args.url, verbose=False).predict(repo, q, api_name="/ask") if i % 50 == 0 else \
                client.predict(repo, q, api_name="/ask")
            ok = isinstance(out, (list, tuple)) and len(out) == 4
            return time.perf_counter() - t, None if ok else f"bad output shape: {type(out)}"
        except Exception as e:
            return time.perf_counter() - t, f"{type(e).__name__}: {e}"[:200]

    start = time.perf_counter()
    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(one, range(args.requests)))
    wall = time.perf_counter() - start
    lat = sorted(r[0] for r in results)
    errors = [r[1] for r in results if r[1]]
    pct = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))]
    print(f"{args.requests} requests, concurrency {args.concurrency}, {wall:.1f}s wall, "
          f"{args.requests / wall:.1f} req/s")
    print(f"latency  p50 {statistics.median(lat):.2f}s  p95 {pct(0.95):.2f}s  max {lat[-1]:.2f}s")
    print(f"errors   {len(errors)}" + ("".join(f"\n  - {e}" for e in sorted(set(errors))[:5]) if errors else ""))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
