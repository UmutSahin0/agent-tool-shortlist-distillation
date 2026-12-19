"""Retrieval and calibration metrics."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def recall_at_k(ranked: Sequence[str], gold: str, k: int) -> float:
    return float(gold in list(ranked)[:k])


def reciprocal_rank(ranked: Sequence[str], gold: str) -> float:
    ranked = list(ranked)
    return 1.0 / (ranked.index(gold) + 1) if gold in ranked else 0.0


def r_precision(ranked: Sequence[str], relevant: set[str]) -> float:
    """P@R: precision of the top-R list, R = number of relevant items.

    At a decision point the relevant set is the set of tools still required
    by the task (remaining gold tools), so R can be > 1.
    """
    r = len(relevant)
    if r == 0:
        return 0.0
    return len(set(list(ranked)[:r]) & relevant) / r


def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    p, y = np.asarray(probs, float), np.asarray(labels, float)
    if len(p) == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """Equal-width-bin ECE: sum_b |B|/N * |acc(B) - conf(B)|."""
    p, y = np.asarray(probs, float), np.asarray(labels, float)
    if len(p) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def percentile(values: Sequence[float], q: float) -> float | None:
    v = [x for x in values if x is not None]
    return float(np.percentile(v, q)) if v else None
