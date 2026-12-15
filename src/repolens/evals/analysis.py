"""Error analysis for localization results: paired deltas with bootstrap CIs, win/loss counts, per-repo means.

Usage: python -m repolens.evals.analysis results/localization.jsonl > results/analysis.md
"""
from __future__ import annotations

import random
import re
import sys
from collections import defaultdict

from .localize import load_rows

SYSTEMS = ("bm25", "dense", "hybrid", "hybrid+graph")
COMPARISONS = (("hybrid", "bm25"), ("hybrid", "dense"), ("hybrid+graph", "hybrid"))
METRICS = ("file_r@5", "chunk_mrr@10")


def repo_of(instance_id: str) -> str:
    owner, rest = instance_id.split("__", 1)
    return owner + "/" + re.sub(r"-\d+$", "", rest)


def bootstrap_ci(diffs: list[float], n: int = 10000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean paired difference."""
    if len(set(diffs)) <= 1:
        m = diffs[0] if diffs else 0.0
        return (m, m)
    rng, k = random.Random(seed), len(diffs)
    means = sorted(sum(rng.choices(diffs, k=k)) / k for _ in range(n))
    a = (1 - level) / 2
    return (means[int(a * n)], means[int((1 - a) * n) - 1])


def _by_system(rows: list[dict], metric: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for r in rows:
        if metric in r:
            out[r["system"]][r["instance_id"]] = r[metric]
    return out


def compare(rows: list[dict], a: str, b: str, metric: str) -> dict:
    s = _by_system(rows, metric)
    ids = sorted(set(s[a]) & set(s[b]), key=lambda i: int(re.search(r"(\d+)$", i).group(1)) if re.search(r"\d+$", i) else 0)
    diffs = [s[a][i] - s[b][i] for i in ids]
    return {"n": len(ids), "delta": sum(diffs) / len(diffs) if diffs else 0.0, "ci": bootstrap_ci(diffs),
            "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs), "ties": sum(d == 0 for d in diffs),
            "lost_on": [i for i, d in zip(ids, diffs, strict=False) if d < 0]}


def by_repo(rows: list[dict], metric: str) -> dict[str, dict[str, tuple[float, int]]]:
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if metric in r:
            acc[repo_of(r["instance_id"])][r["system"]].append(r[metric])
    return {repo: {sys_: (sum(v) / len(v), len(v)) for sys_, v in d.items()} for repo, d in sorted(acc.items())}


def report(rows: list[dict]) -> str:
    lines = ["# Localization error analysis", "",
             "Paired differences over the same issues, with 95% bootstrap confidence intervals (10,000 resamples).", "",
             "| Comparison | Metric | Δ (points) | 95% CI | Wins / losses / ties |", "| --- | --- | --- | --- | --- |"]
    for a, b in COMPARISONS:
        for m in METRICS:
            c = compare(rows, a, b, m)
            lines.append(f"| {a} vs {b} | {m} | {100 * c['delta']:+.1f} | [{100 * c['ci'][0]:+.1f}, {100 * c['ci'][1]:+.1f}] "
                         f"| {c['wins']} / {c['losses']} / {c['ties']} |")
    lines += ["", "## File recall@5 by repository", "",
              "| Repository | Issues | " + " | ".join(SYSTEMS) + " |", "| --- | --- |" + " --- |" * len(SYSTEMS)]
    for repo, d in by_repo(rows, "file_r@5").items():
        n = max(v[1] for v in d.values())
        lines.append(f"| {repo} | {n} | " + " | ".join(f"{100 * d[s][0]:.0f}" if s in d else "-" for s in SYSTEMS) + " |")
    g = compare(rows, "hybrid+graph", "hybrid", "file_r@5")
    lines += ["", "## Where the graph hurt (file recall@5, hybrid+graph < hybrid)", ""]
    lines += [f"- `{i}`" for i in g["lost_on"]] or ["- none"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    paths = (argv if argv is not None else sys.argv[1:]) or ["results/localization.jsonl"]
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(report(load_rows(paths)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
