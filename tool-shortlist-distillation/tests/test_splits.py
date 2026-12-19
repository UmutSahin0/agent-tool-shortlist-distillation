from collections import Counter

import numpy as np
import pandas as pd

from src.dataset import FAMILIES, family_splits, instruction_skeleton
from src.train_catboost import group_folds


def test_split_sizes(all_tasks):
    c = Counter(t.split for t in all_tasks)
    assert c == {"train": 200, "val": 50, "test": 50}
    assert len(all_tasks) >= 300


def test_no_template_family_leakage(all_tasks):
    fams = {s: {t.template_family for t in all_tasks if t.split == s} for s in ("train", "val", "test")}
    assert not fams["train"] & fams["test"]
    assert not fams["train"] & fams["val"]
    assert not fams["val"] & fams["test"]
    # each family lives in exactly one split
    for f in FAMILIES:
        assert len({t.split for t in all_tasks if t.template_family == f.name}) == 1


def test_no_shared_instruction_skeletons(all_tasks):
    """Same template with only names/numbers changed must not appear on both sides."""
    tr = {instruction_skeleton(t.instruction) for t in all_tasks if t.split == "train"}
    te = {instruction_skeleton(t.instruction) for t in all_tasks if t.split == "test"}
    assert not tr & te


def test_every_domain_in_every_split():
    fs = family_splits()
    by = {}
    for f in FAMILIES:
        by.setdefault(fs[f.name], set()).add(f.domain)
    assert by["train"] == by["val"] == by["test"]


def test_task_fields(all_tasks):
    for t in all_tasks:
        assert t.instruction and t.gold_sequence and t.initial_state and t.expected_final_state
        assert t.difficulty in ("easy", "medium", "hard") and t.domain and t.template_family


def test_group_folds_keep_tasks_and_families_together():
    rows = []
    for f in range(8):
        for task in range(3):
            for cand in range(5):
                rows.append({"family": f"fam{f}", "task_id": f"fam{f}-{task}", "x": cand})
    df = pd.DataFrame(rows)
    folds = group_folds(df, 5)
    assert len(folds) == 5
    seen = []
    for tr, te in folds:
        assert not set(df.iloc[tr]["family"]) & set(df.iloc[te]["family"])
        assert not set(df.iloc[tr]["task_id"]) & set(df.iloc[te]["task_id"])
        seen.extend(te)
    assert sorted(seen) == list(range(len(df)))
