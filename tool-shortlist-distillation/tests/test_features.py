import inspect

import pytest

from src.features import (FEATURES, FORBIDDEN_FEATURE_TOKENS, FeatureExtractor, HashEmbedder, TrainStats,
                          Trajectory)
from src.train_catboost import eval_rows, oracle_trajectories, replay_fact_kinds, training_rows


@pytest.fixture(scope="module")
def fx(all_tasks):
    train = [t for t in all_tasks if t.split == "train"][:40]
    emb = HashEmbedder()
    stats = TrainStats.build([tr.as_stats() for tr in oracle_trajectories(train)], emb)
    return FeatureExtractor(emb, stats)


def test_feature_names_have_no_gold_or_future():
    for f in FEATURES:
        assert not any(tok in f for tok in FORBIDDEN_FEATURE_TOKENS), f


def test_extractor_signature_cannot_receive_gold():
    params = set(inspect.signature(FeatureExtractor.rows).parameters)
    assert params == {"self", "instruction", "prefix", "fact_kinds", "candidates", "exclude_family"}


def test_deterministic(all_tasks, fx):
    t = all_tasks[0]
    a = fx.rows(t.instruction, ["find_customer"], {"customer"})
    fx2 = FeatureExtractor(HashEmbedder(), fx.stats)
    b = fx2.rows(t.instruction, ["find_customer"], {"customer"})
    assert a == b


def test_features_ignore_gold_future_and_expected_state(all_tasks, fx):
    t = next(x for x in all_tasks if len(x.gold_sequence) >= 3 and x.split == "test")
    calls = [g.model_dump() for g in t.gold_sequence]
    kinds = replay_fact_kinds(t, calls)
    before = fx.rows(t.instruction, [c["tool"] for c in calls[:1]], kinds[1])
    mutated = t.model_copy(deep=True)
    mutated.gold_sequence = mutated.gold_sequence[:2]  # future steps removed
    mutated.expected_final_state = {"anything": True}
    mutated.required_reads = [["x", "y"]]
    df1 = eval_rows([t], fx, "test")
    df2 = eval_rows([mutated], fx, "test")
    # decision points 0 and 1 share the same prefix -> identical features
    for dp in (f"{t.task_id}#0", f"{t.task_id}#1"):
        a = df1[df1.dp == dp][FEATURES].reset_index(drop=True)
        b = df2[df2.dp == dp][FEATURES].reset_index(drop=True)
        assert a.equals(b)
    assert before == fx.rows(t.instruction, [c["tool"] for c in calls[:1]], kinds[1])


def test_exclude_family_masks_neighbours(all_tasks, fx):
    t = fx.stats.trajectories[0]
    neigh = fx._neighbours(t.instruction, fx.task_context(t.instruction), t.family)
    assert all(fx.stats.trajectories[i].family != t.family for i in neigh)


def test_transition_stats_exclude_family():
    st = TrainStats.build([Trajectory("a", "famA", "x", ["find_customer", "get_order"]),
                           Trajectory("b", "famB", "y", ["find_customer", "get_customer_profile"])],
                          HashEmbedder())
    _, c_all = st.transition("find_customer", "get_order", None)
    _, c_ex = st.transition("find_customer", "get_order", "famA")
    assert c_all == 1 and c_ex == 0


def test_training_rows_labels(all_tasks, fx):
    train = [t for t in all_tasks if t.split == "train"][:5]
    df = training_rows(oracle_trajectories(train), fx)
    per_dp = df.groupby("dp")["label"].sum()
    assert (per_dp == 1).all()
    assert (df.groupby("dp").size() > 1).all()
