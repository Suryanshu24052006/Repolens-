"""Ranking metrics and a significance test, written out so every reported number can be explained."""
from __future__ import annotations

import numpy as np


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(ranked[:k]) & gold) / len(gold)


def mrr_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    for i, d in enumerate(ranked[:k]):
        if d in gold:
            return 1.0 / (i + 1)
    return 0.0


def paired_randomization_test(a: list[float], b: list[float], n: int = 10_000, seed: int = 0) -> float:
    """Two-sided p-value for 'system B differs from system A' on the same questions.

    Randomly swaps each question's pair of scores and counts how often the shuffled mean
    difference is at least as large as the observed one.
    """
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if len(diff) == 0:
        return 1.0
    observed = abs(diff.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n, len(diff)))
    return float((np.abs((signs * diff).mean(1)) >= observed - 1e-12).mean())


def cohen_kappa(a: list[int], b: list[int]) -> float:
    """Agreement between two raters on yes/no labels, corrected for chance (1 = perfect, 0 = chance)."""
    if len(a) != len(b) or not a:
        raise ValueError("need two label lists of the same, non-zero length")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)
