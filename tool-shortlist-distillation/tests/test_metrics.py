import math

import pytest

from src.metrics import brier_score, expected_calibration_error, r_precision, recall_at_k, reciprocal_rank


def test_recall_and_mrr():
    r = ["a", "b", "c", "d"]
    assert recall_at_k(r, "c", 3) == 1.0 and recall_at_k(r, "d", 3) == 0.0
    assert reciprocal_rank(r, "a") == 1.0 and reciprocal_rank(r, "c") == pytest.approx(1 / 3)
    assert reciprocal_rank(r, "z") == 0.0
    assert recall_at_k([], "a", 9) == 0.0


def test_r_precision():
    assert r_precision(["a", "b", "c"], {"a", "c"}) == 0.5
    assert r_precision(["a", "c", "b"], {"a", "c"}) == 1.0
    assert r_precision(["a"], set()) == 0.0


def test_brier():
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert brier_score([0.5, 0.5], [1, 0]) == 0.25
    assert math.isnan(brier_score([], []))


def test_ece():
    assert expected_calibration_error([1.0, 1.0, 0.0], [1, 1, 0]) == 0.0
    # all predictions 0.8, accuracy 0.5 -> ECE 0.3
    assert expected_calibration_error([0.8] * 4, [1, 1, 0, 0]) == pytest.approx(0.3)
    # two bins: 0.2 (acc 0) and 0.9 (acc 1) -> 0.5*0.2 + 0.5*0.1
    assert expected_calibration_error([0.2, 0.2, 0.9, 0.9], [0, 0, 1, 1]) == pytest.approx(0.15)
