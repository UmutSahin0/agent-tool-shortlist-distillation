"""Calibration of raw CatBoost probabilities and fallback-policy selection.

Only validation data is used here. ``fit_calibration`` and
``select_policies`` refuse rows that are not tagged ``split == "val"``.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .features import normalized_entropy
from .metrics import brier_score, expected_calibration_error

K_OPTIONS = [3, 5, 7, 9, 15, "full"]


class Calibrator:
    """Wraps isotonic or Platt (sigmoid) calibration of a raw probability."""

    def __init__(self, method: str):
        assert method in ("isotonic", "sigmoid", "identity")
        self.method = method
        self.model: Any = None

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, raw: np.ndarray, y: np.ndarray) -> "Calibrator":
        if self.method == "isotonic":
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw, y)
        elif self.method == "sigmoid":
            self.model = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(raw), y)
        return self

    def transform(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, float)
        if self.method == "isotonic":
            return np.clip(self.model.predict(raw), 0.0, 1.0)
        if self.method == "sigmoid":
            return self.model.predict_proba(self._logit(raw))[:, 1]
        return raw


def _assert_val(splits: np.ndarray) -> None:
    bad = set(np.unique(splits)) - {"val"}
    if bad:
        raise ValueError(f"calibration/threshold selection must use validation data only, got {bad}")


def fit_calibration(raw: np.ndarray, y: np.ndarray, groups: np.ndarray, splits: np.ndarray,
                    n_folds: int = 5) -> tuple[Calibrator, dict]:
    """Compare isotonic vs sigmoid with grouped CV inside the validation set."""
    _assert_val(splits)
    raw, y, groups = np.asarray(raw, float), np.asarray(y, int), np.asarray(groups)
    n_groups = len(np.unique(groups))
    folds = GroupKFold(n_splits=min(n_folds, n_groups))
    report: dict[str, Any] = {"n_rows": int(len(y)), "n_groups": int(n_groups),
                              "raw": {"brier": brier_score(raw, y), "ece": expected_calibration_error(raw, y)}}
    for method in ("isotonic", "sigmoid"):
        oof = np.zeros_like(raw)
        for tr, te in folds.split(raw, y, groups):
            oof[te] = Calibrator(method).fit(raw[tr], y[tr]).transform(raw[te])
        report[method] = {"brier": brier_score(oof, y), "ece": expected_calibration_error(oof, y)}
    iso, sig = report["isotonic"], report["sigmoid"]
    if iso["brier"] <= sig["brier"] and iso["ece"] <= sig["ece"]:
        best, why = "isotonic", "better Brier and ECE"
    elif sig["brier"] <= iso["brier"] and sig["ece"] <= iso["ece"]:
        best, why = "sigmoid", "better Brier and ECE"
    else:
        best = "isotonic" if iso["brier"] < sig["brier"] else "sigmoid"
        why = "metrics disagree; chose lower Brier"
    report["selected"], report["selection_reason"] = best, why
    return Calibrator(best).fit(raw, y), report


# ---------------------------------------------------------------------------
# Decision-level confidence
# ---------------------------------------------------------------------------

@dataclass
class Decision:
    ranked: list[str]          # tools sorted by calibrated prob desc
    probs: np.ndarray          # calibrated probs aligned with ranked
    p1: float
    margin: float
    entropy: float

    @classmethod
    def from_scores(cls, tools: list[str], cal_probs: np.ndarray) -> "Decision":
        cal_probs = np.asarray(cal_probs, float)
        if len(tools) == 0:
            return cls([], np.zeros(0), 0.0, 0.0, 1.0)
        order = np.argsort(-cal_probs, kind="stable")
        p = cal_probs[order]
        p1 = float(p[0])
        p2 = float(p[1]) if len(p) > 1 else 0.0
        return cls([tools[i] for i in order], p, p1, p1 - p2, normalized_entropy(p))

    def confidence(self) -> dict[str, float]:
        return {"p1": self.p1, "margin": self.margin, "entropy": self.entropy}


def adaptive_k(dec: Decision, tau: float, h_max: float, n_total: int) -> int:
    """Smallest k option whose normalised probability mass >= tau; full if entropy too high."""
    if dec.entropy > h_max or dec.probs.sum() <= 0:
        return n_total
    mass = np.cumsum(dec.probs) / dec.probs.sum()
    for k in K_OPTIONS:
        kk = n_total if k == "full" else min(int(k), n_total)
        if mass[kk - 1] >= tau:
            return kk
    return n_total


def direct_top1(dec: Decision, th: dict[str, float]) -> bool:
    return dec.p1 >= th["p1"] and dec.margin >= th["margin"] and dec.entropy <= th["entropy"]


def select_policies(decisions: list[Decision], golds: list[str], splits: list[str], n_total: int,
                    max_miss: float = 0.02) -> dict:
    """Grid-search adaptive-k and top-1 thresholds on validation decisions."""
    _assert_val(np.asarray(splits))
    n = len(decisions)
    out: dict[str, Any] = {"n_decisions": n, "max_miss": max_miss}

    best = None
    for tau, h in itertools.product([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995, 0.999],
                                    [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]):
        ks = [adaptive_k(d, tau, h, n_total) for d in decisions]
        miss = sum(g not in d.ranked[:k] for d, g, k in zip(decisions, golds, ks)) / max(n, 1)
        mean_k = float(np.mean(ks)) if ks else float(n_total)
        if miss <= max_miss and (best is None or mean_k < best["val_mean_k"] - 1e-9):
            best = {"tau": tau, "h_max": h, "val_miss_rate": miss, "val_mean_k": mean_k}
    out["adaptive"] = best or {"tau": 1.0, "h_max": -1.0, "val_miss_rate": 0.0,
                               "val_mean_k": float(n_total), "note": "no setting met the miss constraint; always full"}

    best1 = None
    for p1, mg, h in itertools.product([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99],
                                       [0.0, 0.1, 0.2, 0.3, 0.5],
                                       [0.3, 0.5, 0.7, 0.9, 1.01]):
        th = {"p1": p1, "margin": mg, "entropy": h}
        direct = [direct_top1(d, th) for d in decisions]
        wrong = sum(dr and (not d.ranked or d.ranked[0] != g) for d, g, dr in zip(decisions, golds, direct))
        miss = wrong / max(n, 1)
        rate = sum(direct) / max(n, 1)
        if miss <= max_miss and (best1 is None or rate > best1["val_direct_rate"] + 1e-9):
            best1 = {**th, "val_miss_rate": miss, "val_direct_rate": rate}
    out["top1"] = best1 or {"p1": math.inf, "margin": math.inf, "entropy": -1.0,
                            "val_miss_rate": 0.0, "val_direct_rate": 0.0, "note": "never direct"}
    return out
