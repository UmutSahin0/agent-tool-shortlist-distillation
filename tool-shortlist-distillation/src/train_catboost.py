"""Build (decision point x candidate) rows and train the CatBoost shortlister."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import GroupKFold

from .dataset import _seed
from .environment import SimEnv
from .features import CAT_FEATURES, FEATURES, FeatureExtractor, Trajectory, sample_candidates
from .metrics import recall_at_k, reciprocal_rank
from .schemas import Task

CB_PARAMS = dict(iterations=600, depth=6, learning_rate=0.05, loss_function="Logloss",
                 random_seed=0, thread_count=4, verbose=False, allow_writing_files=False)


@dataclass
class ExecTrajectory:
    """A successful trajectory: the clean (successful) tool calls in execution order."""
    task: Task
    calls: list[dict[str, Any]]  # [{"tool":..., "arguments":...}]
    source: str                  # "llm" or "oracle"

    def as_stats(self) -> Trajectory:
        return Trajectory(self.task.task_id, self.task.template_family, self.task.instruction,
                          [c["tool"] for c in self.calls])


def oracle_trajectories(tasks: list[Task]) -> list[ExecTrajectory]:
    return [ExecTrajectory(t, [g.model_dump() for g in t.gold_sequence], "oracle") for t in tasks]


def replay_fact_kinds(task: Task, calls: list[dict]) -> list[set[str]]:
    """Fact kinds available *before* each call, obtained by replaying the calls."""
    env = SimEnv(task.initial_state)
    out = []
    for c in calls:
        out.append(env.fact_kinds())
        env.call(c["tool"], c["arguments"])
    return out


def training_rows(trajs: list[ExecTrajectory], fx: FeatureExtractor) -> pd.DataFrame:
    """Positive = tool used at that step in a successful trajectory; negatives = sampled others."""
    rows = []
    for tr in trajs:
        kinds_seq = replay_fact_kinds(tr.task, tr.calls)
        tools = [c["tool"] for c in tr.calls]
        for step, (pos, kinds) in enumerate(zip(tools, kinds_seq)):
            cands = sample_candidates(fx, tr.task.instruction, pos, seed=_seed(tr.task.task_id, step))
            for r in fx.rows(tr.task.instruction, tools[:step], kinds, cands,
                             exclude_family=tr.task.template_family):
                r.update(label=int(r["tool"] == pos), task_id=tr.task.task_id,
                         family=tr.task.template_family, dp=f"{tr.task.task_id}#{step}", split="train",
                         source=tr.source)
                rows.append(r)
    return pd.DataFrame(rows)


def eval_rows(tasks: list[Task], fx: FeatureExtractor, split: str) -> pd.DataFrame:
    """All candidates at every gold decision point (gold prefix)."""
    rows = []
    for t in tasks:
        calls = [g.model_dump() for g in t.gold_sequence]
        kinds_seq = replay_fact_kinds(t, calls)
        tools = [c["tool"] for c in calls]
        for step, (pos, kinds) in enumerate(zip(tools, kinds_seq)):
            for r in fx.rows(t.instruction, tools[:step], kinds):
                r.update(label=int(r["tool"] == pos), task_id=t.task_id, family=t.template_family,
                         dp=f"{t.task_id}#{step}", split=split, remaining="|".join(sorted(set(tools[step:]))))
                rows.append(r)
    return pd.DataFrame(rows)


class ToolRanker:
    def __init__(self, model: Optional[CatBoostClassifier] = None):
        self.model = model

    def _pool(self, df: pd.DataFrame, with_label: bool = False) -> Pool:
        X = df[FEATURES].copy()
        for c in CAT_FEATURES:
            X[c] = X[c].astype(str)
        return Pool(X, label=df["label"].values if with_label else None, cat_features=CAT_FEATURES)

    def fit(self, df: pd.DataFrame) -> "ToolRanker":
        self.model = CatBoostClassifier(**CB_PARAMS)
        self.model.fit(self._pool(df, True))
        return self

    def predict_raw(self, rows) -> np.ndarray:
        df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        if len(df) == 0:
            return np.zeros(0)
        return self.model.predict_proba(self._pool(df))[:, 1]

    def save(self, path: Path) -> None:
        self.model.save_model(str(path))

    @classmethod
    def load(cls, path: Path) -> "ToolRanker":
        m = CatBoostClassifier()
        m.load_model(str(path))
        return cls(m)

    def feature_importance(self) -> dict[str, float]:
        return dict(sorted(zip(FEATURES, map(float, self.model.get_feature_importance())),
                           key=lambda kv: -kv[1]))


def ranking_metrics(df: pd.DataFrame, score_col: str = "score") -> dict[str, float]:
    rec = {3: [], 5: [], 9: []}
    mrr, top1 = [], []
    for _, g in df.groupby("dp", sort=False):
        ranked = g.sort_values(score_col, ascending=False, kind="stable")["tool"].tolist()
        gold = g.loc[g["label"] == 1, "tool"].iloc[0]
        for k in rec:
            rec[k].append(recall_at_k(ranked, gold, k))
        mrr.append(reciprocal_rank(ranked, gold))
        top1.append(float(ranked[0] == gold))
    return {"recall@3": float(np.mean(rec[3])), "recall@5": float(np.mean(rec[5])),
            "recall@9": float(np.mean(rec[9])), "mrr": float(np.mean(mrr)), "top1": float(np.mean(top1)),
            "n_decisions": len(mrr)}


def group_folds(df: pd.DataFrame, n_folds: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold by template_family; all candidate rows of a task stay in one fold."""
    groups = df["family"].values
    k = min(n_folds, len(np.unique(groups)))
    if k < 2:
        return []
    return list(GroupKFold(n_splits=k).split(df, groups=groups))


def grouped_cv(train_df: pd.DataFrame, n_folds: int = 5) -> dict[str, Any]:
    folds = group_folds(train_df, n_folds)
    if not folds:
        return {"skipped": "fewer than 2 families"}
    k = len(folds)
    oof = np.zeros(len(train_df))
    fold_tasks = []
    for tr, te in folds:
        assert not set(train_df.iloc[tr]["task_id"]) & set(train_df.iloc[te]["task_id"])
        oof[te] = ToolRanker().fit(train_df.iloc[tr]).predict_raw(train_df.iloc[te])
        fold_tasks.append(int(train_df.iloc[te]["task_id"].nunique()))
    d = train_df.assign(score=oof)
    m = ranking_metrics(d)
    m.update(n_folds=k, tasks_per_fold=fold_tasks,
             note="OOF on sampled candidates (positive + hard negatives), not the full catalog")
    return m
