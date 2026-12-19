import numpy as np
import pytest

from src.calibrate import Calibrator, Decision, adaptive_k, fit_calibration, select_policies


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0, 1, n)
    y = (rng.uniform(0, 1, n) < raw ** 2).astype(int)  # raw is over-confident
    groups = np.array([f"g{i % 10}" for i in range(n)])
    return raw, y, groups


def test_calibration_rejects_non_validation_rows():
    raw, y, g = _data()
    with pytest.raises(ValueError):
        fit_calibration(raw, y, g, np.array(["test"] * len(y)))
    with pytest.raises(ValueError):
        fit_calibration(raw, y, g, np.array(["val"] * (len(y) - 1) + ["train"]))


def test_calibration_selects_method_and_improves_brier():
    raw, y, g = _data()
    cal, rep = fit_calibration(raw, y, g, np.array(["val"] * len(y)))
    assert rep["selected"] in ("isotonic", "sigmoid")
    assert rep[rep["selected"]]["brier"] < rep["raw"]["brier"]
    p = cal.transform(np.linspace(0, 1, 50))
    assert ((p >= 0) & (p <= 1)).all()


def test_isotonic_monotone():
    raw, y, _ = _data()
    c = Calibrator("isotonic").fit(raw, y)
    p = c.transform(np.linspace(0, 1, 100))
    assert (np.diff(p) >= -1e-12).all()


def test_policy_selection_validation_only_and_respects_miss():
    decs, golds = [], []
    tools = [f"t{i}" for i in range(20)]
    rng = np.random.default_rng(1)
    for i in range(100):
        p = rng.dirichlet(np.ones(20) * 0.3)
        d = Decision.from_scores(tools, p)
        decs.append(d)
        golds.append(d.ranked[0] if i % 10 else d.ranked[4])
    with pytest.raises(ValueError):
        select_policies(decs, golds, ["test"] * 100, 20)
    pol = select_policies(decs, golds, ["val"] * 100, 20, max_miss=0.02)
    assert pol["adaptive"]["val_miss_rate"] <= 0.02
    assert pol["top1"]["val_miss_rate"] <= 0.02
    ks = [adaptive_k(d, pol["adaptive"]["tau"], pol["adaptive"]["h_max"], 20) for d in decs]
    assert np.mean([g not in d.ranked[:k] for d, g, k in zip(decs, golds, ks)]) <= 0.02
