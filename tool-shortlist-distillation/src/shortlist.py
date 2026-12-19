"""Shortlisting strategies (arms B-F) built on top of the feature extractor and ranker."""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .agent import ShortlistResult
from .calibrate import Calibrator, Decision, adaptive_k, direct_top1
from .environment import CATALOG, TOOLS
from .features import FeatureExtractor
from .train_catboost import ToolRanker


class StaticShortlister:
    """BM25 or e5 top-k over the instruction (same list at every step)."""

    def __init__(self, fx: FeatureExtractor, method: str, k: int = 9):
        assert method in ("bm25", "e5")
        self.fx, self.method, self.k = fx, method, k

    def ranked(self, instruction: str) -> list[str]:
        return self.fx.rank_bm25(instruction) if self.method == "bm25" else self.fx.rank_e5(instruction)

    def __call__(self, instruction: str, prefix: list[str], kinds: set[str]) -> ShortlistResult:
        t0 = time.perf_counter()
        tools = self.ranked(instruction)[: self.k]
        return ShortlistResult(tools=tools, latency_ms=(time.perf_counter() - t0) * 1000)


class CatBoostShortlister:
    """mode: 'topk' (fixed k), 'adaptive' (k from calibrated mass), 'top1' (direct, else full)."""

    def __init__(self, fx: FeatureExtractor, ranker: ToolRanker, calibrator: Optional[Calibrator],
                 mode: str = "topk", k: int = 9, policy: Optional[dict] = None):
        assert mode in ("topk", "adaptive", "top1")
        self.fx, self.ranker, self.cal, self.mode, self.k = fx, ranker, calibrator, mode, k
        self.policy = policy or {}

    def decide(self, instruction: str, prefix: list[str], kinds: set[str]) -> Decision:
        rows = self.fx.rows(instruction, prefix, kinds)
        raw = self.ranker.predict_raw(rows)
        cal = self.cal.transform(raw) if self.cal is not None else raw
        # isotonic ties: break by raw score so the ranking is never worse than raw
        order_key = cal + 1e-9 * raw
        dec = Decision.from_scores([r["tool"] for r in rows], order_key)
        dec.probs = np.clip(dec.probs, 0, 1)
        return dec

    def __call__(self, instruction: str, prefix: list[str], kinds: set[str]) -> ShortlistResult:
        t0 = time.perf_counter()
        dec = self.decide(instruction, prefix, kinds)
        n = len(CATALOG)
        fallback = None
        if self.mode == "topk":
            tools = dec.ranked[: self.k]
        elif self.mode == "adaptive":
            a = self.policy["adaptive"]
            k = adaptive_k(dec, a["tau"], a["h_max"], n)
            tools = dec.ranked[:k]
            fallback = k >= n
        else:
            if direct_top1(dec, self.policy["top1"]):
                tools, fallback = dec.ranked[:1], False
            else:
                tools, fallback = list(TOOLS), True
        return ShortlistResult(tools=tools, latency_ms=(time.perf_counter() - t0) * 1000, fallback=fallback,
                               confidence=dec.confidence(), full=len(tools) >= n)
