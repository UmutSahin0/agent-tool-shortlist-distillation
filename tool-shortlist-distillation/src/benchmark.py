"""Offline retrieval evaluation, latency benchmark and end-to-end agent benchmark."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import psutil

from .agent import FINISH_SCHEMA, ShortlistResult, full_catalog, run_episode
from .calibrate import Calibrator, Decision, adaptive_k, direct_top1, fit_calibration, select_policies
from .environment import CATALOG, FINISH_TOOL, TOOLS
from .features import Embedder, FeatureExtractor, TrainStats
from .local_llm import LLMBackend
from .metrics import (brier_score, expected_calibration_error, percentile, r_precision, recall_at_k,
                      reciprocal_rank)
from .schemas import Task
from .shortlist import CatBoostShortlister, StaticShortlister
from .train_catboost import ExecTrajectory, ToolRanker, eval_rows, grouped_cv, training_rows

N_TOOLS = len(CATALOG)


def peak_rss_mb() -> float:
    p = psutil.Process()
    mi = p.memory_info()
    peak = getattr(mi, "peak_wset", None)  # Windows
    if peak is None:
        try:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        except Exception:  # noqa: BLE001
            peak = mi.rss
    return round(peak / 2**20, 1)


# ---------------------------------------------------------------------------
# Schema token counts
# ---------------------------------------------------------------------------

def schema_token_counts(llm: Optional[LLMBackend]) -> tuple[dict[str, int], str]:
    """Tokens each tool's schema line adds to the prompt."""
    from .agent import build_system, build_user
    if llm is not None:
        try:
            user = build_user("x", [])
            base = llm.count_tokens(build_system([]), user)
            if base is not None:
                out = {FINISH_TOOL: 0}
                for t in CATALOG:
                    out[t.name] = llm.count_tokens(build_system([t.name]), user) - base
                return out, "count_tokens API (exact)"
        except Exception as e:  # noqa: BLE001
            print(f"  count_tokens failed ({e}); using chars/4 estimate")
    out = {t.name: max(1, len(json.dumps(t.prompt_schema(), ensure_ascii=False)) // 4) for t in CATALOG}
    out[FINISH_TOOL] = len(json.dumps(FINISH_SCHEMA)) // 4
    return out, "estimate: characters/4 (no API)"


# ---------------------------------------------------------------------------
# Training a variant (llm-trained / oracle-trained)
# ---------------------------------------------------------------------------

def train_variant(name: str, trajs: list[ExecTrajectory], embedder: Embedder, val_tasks: list[Task],
                  out: Path, max_miss: float, log=print) -> dict[str, Any]:
    t0 = time.perf_counter()
    stats = TrainStats.build([t.as_stats() for t in trajs], embedder)
    fx = FeatureExtractor(embedder, stats)
    tr = training_rows(trajs, fx)
    pos = int(tr["label"].sum())
    neg = int(len(tr) - pos)
    log(f"  [{name}] training rows={len(tr)} pos={pos} neg={neg} (1:{neg / max(pos, 1):.1f})")
    tr.to_parquet(out / f"training_rows_{name}.parquet", index=False)
    cv = grouped_cv(tr)
    log(f"  [{name}] grouped CV (sampled candidates): {json.dumps({k: cv.get(k) for k in ('recall@3', 'recall@9', 'mrr')})}")
    ranker = ToolRanker().fit(tr)
    ranker.save(out / f"model_{name}.cbm")

    va = eval_rows(val_tasks, fx, "val")
    va["raw"] = ranker.predict_raw(va)
    cal, cal_report = fit_calibration(va["raw"].values, va["label"].values, va["family"].values, va["split"].values)
    va["cal"] = cal.transform(va["raw"].values)
    decisions, golds = _decisions(va)
    policy = select_policies(decisions, golds, ["val"] * len(golds), N_TOOLS, max_miss)
    cal_report["val_top1_ece"] = _top1_ece(decisions, golds)
    with open(out / f"calibrator_{name}.pkl", "wb") as fh:
        pickle.dump(cal, fh)
    (out / f"calibration_{name}.json").write_text(json.dumps(cal_report, indent=2), encoding="utf-8")
    (out / f"fallback_policy_{name}.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    (out / f"trajectories_{name}.json").write_text(json.dumps(
        [{"task_id": t.task.task_id, "calls": t.calls, "source": t.source} for t in trajs], ensure_ascii=False),
        encoding="utf-8")
    info = {"variant": name, "n_trajectories": len(trajs), "n_rows": len(tr), "n_pos": pos, "n_neg": neg,
            "pos_neg_ratio": f"1:{neg / max(pos, 1):.2f}", "cv": cv, "calibration": cal_report,
            "policy": policy, "feature_importance": ranker.feature_importance(),
            "train_seconds": round(time.perf_counter() - t0, 1)}
    (out / f"train_info_{name}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(f"  [{name}] calibration selected={cal_report['selected']} ({cal_report['selection_reason']}); "
        f"adaptive={policy['adaptive']}; top1={policy['top1']}")
    return info


def load_variant(name: str, out: Path, embedder: Embedder, tasks_by_id: dict[str, Task]):
    trajs = json.loads((out / f"trajectories_{name}.json").read_text(encoding="utf-8"))
    ex = [ExecTrajectory(tasks_by_id[t["task_id"]], t["calls"], t["source"]) for t in trajs]
    stats = TrainStats.build([t.as_stats() for t in ex], embedder)
    fx = FeatureExtractor(embedder, stats)
    ranker = ToolRanker.load(out / f"model_{name}.cbm")
    with open(out / f"calibrator_{name}.pkl", "rb") as fh:
        cal = pickle.load(fh)
    policy = json.loads((out / f"fallback_policy_{name}.json").read_text(encoding="utf-8"))
    return fx, ranker, cal, policy


def _decisions(df: pd.DataFrame, col: str = "cal") -> tuple[list[Decision], list[str]]:
    decs, golds = [], []
    for _, g in df.groupby("dp", sort=False):
        key = g[col].values + 1e-9 * g["raw"].values
        d = Decision.from_scores(g["tool"].tolist(), key)
        decs.append(d)
        golds.append(g.loc[g["label"] == 1, "tool"].iloc[0])
    return decs, golds


def _top1_ece(decs: list[Decision], golds: list[str]) -> dict[str, float]:
    conf = [min(max(d.p1, 0.0), 1.0) for d in decs]
    corr = [int(d.ranked[0] == g) for d, g in zip(decs, golds)]
    return {"ece": expected_calibration_error(conf, corr), "brier": brier_score(conf, corr),
            "mean_conf": float(np.mean(conf)), "accuracy": float(np.mean(corr))}


# ---------------------------------------------------------------------------
# Offline retrieval on test decision points (gold prefix)
# ---------------------------------------------------------------------------

def _rank_metrics(rankings: list[list[str]], golds: list[str], remaining: list[set[str]]) -> dict[str, float]:
    return {
        "recall@3": float(np.mean([recall_at_k(r, g, 3) for r, g in zip(rankings, golds)])),
        "recall@5": float(np.mean([recall_at_k(r, g, 5) for r, g in zip(rankings, golds)])),
        "recall@9": float(np.mean([recall_at_k(r, g, 9) for r, g in zip(rankings, golds)])),
        "mrr": float(np.mean([reciprocal_rank(r, g) for r, g in zip(rankings, golds)])),
        "p@r": float(np.mean([r_precision(r, rem) for r, rem in zip(rankings, remaining)])),
        "top1": float(np.mean([r[0] == g for r, g in zip(rankings, golds)])),
        "n_decisions": len(golds),
    }


def offline_eval(test_tasks: list[Task], base_fx: FeatureExtractor, variants: dict[str, tuple]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    gold_df = eval_rows(test_tasks, base_fx, "test")
    groups = list(gold_df.groupby("dp", sort=False))
    golds = [g.loc[g["label"] == 1, "tool"].iloc[0] for _, g in groups]
    remaining = [set(g["remaining"].iloc[0].split("|")) for _, g in groups]
    instr = {t.task_id: t.instruction for t in test_tasks}
    task_of = [dp.split("#")[0] for dp, _ in groups]
    res["bm25"] = _rank_metrics([base_fx.rank_bm25(instr[t]) for t in task_of], golds, remaining)
    res["e5"] = _rank_metrics([base_fx.rank_e5(instr[t]) for t in task_of], golds, remaining)
    for name, (fx, ranker, cal, policy) in variants.items():
        df = eval_rows(test_tasks, fx, "test")
        df["raw"] = ranker.predict_raw(df)
        df["cal"] = cal.transform(df["raw"].values)
        decs, g2 = _decisions(df)
        m = _rank_metrics([d.ranked for d in decs], g2, remaining)
        m["row_brier_raw"] = brier_score(df["raw"], df["label"])
        m["row_ece_raw"] = expected_calibration_error(df["raw"], df["label"])
        m["row_brier_cal"] = brier_score(df["cal"], df["label"])
        m["row_ece_cal"] = expected_calibration_error(df["cal"], df["label"])
        raw_decs, _ = _decisions(df, "raw")
        m["top1_calibration_raw"] = _top1_ece(raw_decs, g2)
        m["top1_calibration_cal"] = _top1_ece(decs, g2)
        a, t1 = policy["adaptive"], policy["top1"]
        ks = [adaptive_k(d, a["tau"], a["h_max"], N_TOOLS) for d in decs]
        m["adaptive_mean_k"] = float(np.mean(ks))
        m["adaptive_miss_rate"] = float(np.mean([g not in d.ranked[:k] for d, g, k in zip(decs, g2, ks)]))
        m["adaptive_full_rate"] = float(np.mean([k >= N_TOOLS for k in ks]))
        direct = [direct_top1(d, t1) for d in decs]
        m["top1_direct_rate"] = float(np.mean(direct))
        m["top1_direct_miss_rate"] = float(np.mean([dr and d.ranked[0] != g for d, g, dr in zip(decs, g2, direct)]))
        res[f"catboost[{name}]"] = m
    return res


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------

def latency_bench(fn, inputs: list[tuple], warmup: int, repeats: int) -> dict[str, float]:
    for i in range(warmup):
        fn(*inputs[i % len(inputs)])
    ts = []
    for i in range(repeats):
        t0 = time.perf_counter()
        fn(*inputs[i % len(inputs)])
        ts.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": percentile(ts, 50), "p95_ms": percentile(ts, 95), "mean_ms": float(np.mean(ts)),
            "n": repeats, "warmup": warmup}


def latency_suite(test_tasks: list[Task], base_fx: FeatureExtractor, variants: dict, warmup: int,
                  repeats: int, embedder: Embedder) -> dict[str, Any]:
    from .train_catboost import replay_fact_kinds
    inputs = []
    for t in test_tasks:
        calls = [g.model_dump() for g in t.gold_sequence]
        for step, kinds in enumerate(replay_fact_kinds(t, calls)):
            inputs.append((t.instruction, [c["tool"] for c in calls[:step]], kinds))
    out: dict[str, Any] = {"note": "per-task instruction embedding/BM25 context is cached after first step; "
                                   "cold e5 query encoding is reported separately"}
    for name, (fx, ranker, cal, policy) in variants.items():
        sl = CatBoostShortlister(fx, ranker, cal, "topk", 9, policy)
        for t in test_tasks:
            fx.task_context(t.instruction)
        out[f"catboost[{name}]"] = latency_bench(sl, inputs, warmup, repeats)
    for t in test_tasks:
        base_fx.task_context(t.instruction)
    out["bm25"] = latency_bench(StaticShortlister(base_fx, "bm25"), inputs, warmup, repeats)
    out["e5"] = latency_bench(StaticShortlister(base_fx, "e5"), inputs, warmup, repeats)
    texts = [(t.instruction,) for t in test_tasks]
    out["e5_query_encode_cold"] = latency_bench(lambda s: embedder.encode([s], "query"), texts,
                                                min(warmup, 5), min(repeats, 100))
    return out


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------

def make_arms(base_fx: FeatureExtractor, variants: dict, arm_names: list[str]) -> dict[str, tuple]:
    """name -> (shortlister, cache_system, native_tool_calling)."""
    arms: dict[str, tuple] = {}
    for a in arm_names:
        if a == "A_full":
            arms[a] = (full_catalog, False, False)
        elif a == "A_full_cached":
            arms[a] = (full_catalog, True, False)
        elif a == "A_native":
            arms[a] = (full_catalog, False, True)
        elif a == "B_bm25_top9":
            arms[a] = (StaticShortlister(base_fx, "bm25", 9), False, False)
        elif a == "C_e5_top9":
            arms[a] = (StaticShortlister(base_fx, "e5", 9), False, False)
    for vname, (fx, ranker, cal, policy) in variants.items():
        for a, mode, native in (("D_cb_top9", "topk", False), ("E_cb_adaptive", "adaptive", False),
                                ("F_cb_top1_fallback", "top1", False), ("D_cb_top9_native", "topk", True)):
            if a in arm_names:
                arms[f"{a}[{vname}]"] = (CatBoostShortlister(fx, ranker, cal, mode, 9, policy), False, native)
    return arms


def llm_offline_eval(test_tasks: list[Task], llm: LLMBackend, prices: dict, log=print,
                     modes: tuple = ("json", "native")) -> dict[str, Any]:
    """LLM as the tool chooser at the same gold decision points CatBoost is scored on.

    Full catalog, gold history (with real observations). Reports tool accuracy and
    action accuracy (tool + arguments produce the same state/reads as the gold call).
    """
    from .agent import decide
    from .environment import PreconditionError, SimEnv, ToolError, state_signature
    from .schemas import StepRecord
    out: dict[str, Any] = {}
    for mode, native in (("json", False), ("native", True)):
        if mode not in modes:
            continue
        recs = []
        for t in test_tasks:
            env = SimEnv(t.initial_state)
            hist: list[StepRecord] = []
            for step, g in enumerate(t.gold_sequence):
                dec, resps, repaired = decide(llm, t.instruction, hist, list(TOOLS), native)
                gold_env = SimEnv(t.initial_state)
                gold_env.state, gold_env.facts = _clone(env.state), set(env.facts)
                gold_env.call(g.tool, g.arguments)
                action_ok = False
                if dec is not None and dec.tool == g.tool:
                    test_env = SimEnv(t.initial_state)
                    test_env.state, test_env.facts = _clone(env.state), set(env.facts)
                    try:
                        test_env.call(dec.tool, dec.arguments)
                        action_ok = (state_signature(test_env.state) == state_signature(gold_env.state)
                                     and sorted(map(tuple, test_env.state["reads"]))
                                     == sorted(map(tuple, gold_env.state["reads"])))
                    except (ToolError, PreconditionError):
                        action_ok = False
                recs.append({"task_id": t.task_id, "step": step, "gold": g.tool,
                             "pred": dec.tool if dec else None, "tool_ok": bool(dec and dec.tool == g.tool),
                             "action_ok": action_ok, "parse_failed": dec is None, "repaired": repaired,
                             "lat": [r.latency_ms for r in resps],
                             "tin": sum(r.input_tokens for r in resps), "tout": sum(r.output_tokens for r in resps),
                             "error": next((r.error for r in resps if r.error), None)})
                obs = env.call(g.tool, g.arguments)
                hist.append(StepRecord(step=step, tool=g.tool, arguments=g.arguments, ok=True, observation=obs))
        n = len(recs)
        tin, tout = sum(r["tin"] for r in recs), sum(r["tout"] for r in recs)
        cost = (tin * prices["price_input"] + tout * prices["price_output"]) / 1e6
        lat = [x for r in recs for x in r["lat"]]
        out[f"llm_{mode}[full catalog]"] = {
            "n_decisions": n, "tool_top1": float(np.mean([r["tool_ok"] for r in recs])),
            "action_accuracy": float(np.mean([r["action_ok"] for r in recs])),
            "parse_failure_rate": float(np.mean([r["parse_failed"] for r in recs])),
            "repair_rate": float(np.mean([r["repaired"] for r in recs])),
            "api_errors": sum(r["error"] is not None for r in recs),
            "latency_p50_ms": percentile(lat, 50), "latency_p95_ms": percentile(lat, 95),
            "mean_input_tokens": tin / max(n, 1), "cost_usd": cost, "cost_per_decision_usd": cost / max(n, 1),
            "records": recs,
        }
        m = out[f"llm_{mode}[full catalog]"]
        log(f"  LLM offline ({mode}): tool top-1 {m['tool_top1']:.3f}, action acc {m['action_accuracy']:.3f}, "
            f"p50 {m['latency_p50_ms']:.0f} ms, ${cost:.4f}")
    return out


def _clone(state: dict) -> dict:
    import copy
    return copy.deepcopy(state)


def e2e(arms: dict[str, tuple], test_tasks: list[Task], warmup_tasks: list[Task], llm: LLMBackend,
        schema_tokens: dict[str, int], raw_path: Path, log=print) -> list[dict]:
    for t in warmup_tasks:  # not recorded
        run_episode(t, llm, full_catalog, schema_tokens)
    log(f"  warm-up done ({len(warmup_tasks)} tasks)")
    rows = []
    with open(raw_path, "w", encoding="utf-8") as fh:
        for arm, (sl, cache, native) in arms.items():
            t0 = time.perf_counter()
            for t in test_tasks:
                ep = run_episode(t, llm, sl, schema_tokens, cache_system=cache, native=native)
                ep["arm"] = arm
                fh.write(json.dumps(ep, ensure_ascii=False, default=float) + "\n")
                rows.append(ep)
            ok = sum(r["success"] for r in rows if r["arm"] == arm)
            log(f"  arm {arm}: {ok}/{len(test_tasks)} success ({time.perf_counter() - t0:.0f}s)")
    return rows


def summarize_e2e(rows: list[dict], prices: dict[str, float]) -> list[dict]:
    out = []
    for arm in dict.fromkeys(r["arm"] for r in rows):
        eps = [r for r in rows if r["arm"] == arm]
        calls = [c for e in eps for c in e["calls"]]
        llm_lat = [x for c in calls for x in c["llm_latency_ms"]]
        sl_lat = [c["shortlist_latency_ms"] for c in calls]
        tin = sum(c["input_tokens"] for c in calls)
        tout = sum(c["output_tokens"] for c in calls)
        cr = sum(c["cache_read_tokens"] for c in calls)
        cw = sum(c["cache_write_tokens"] for c in calls)
        cost = (tin * prices["price_input"] + tout * prices["price_output"] + cr * prices["price_cache_read"]
                + cw * prices["price_cache_write"]) / 1e6
        n_succ = sum(e["success"] for e in eps)
        fb = [c["fallback"] for c in calls if c["fallback"] is not None]
        out.append({
            "arm": arm, "n_tasks": len(eps), "success_rate": n_succ / len(eps),
            "mean_tool_steps": float(np.mean([e["n_tool_steps"] for e in eps])),
            "n_decisions": len(calls), "n_llm_calls": sum(c["n_llm_calls"] for c in calls),
            "parse_error_rate": float(np.mean([c["parse_error_first"] for c in calls])) if calls else None,
            "parse_failure_episodes": sum(e["status"] == "parse_failure" for e in eps),
            "api_error_episodes": sum(e["status"] == "api_error" for e in eps),
            "invalid_tool_rate": float(np.mean([bool(c.get("invalid_tool")) for c in calls])) if calls else None,
            "fallback_rate": float(np.mean(fb)) if fb else None,
            "mean_shortlist_size": float(np.mean([c["shortlist_size"] for c in calls])) if calls else None,
            "mean_schema_tokens": float(np.mean([c["schema_tokens"] for c in calls])) if calls else None,
            "mean_input_tokens_per_call": (tin + cr + cw) / max(len(llm_lat), 1),
            "input_tokens": tin, "output_tokens": tout, "cache_read_tokens": cr, "cache_write_tokens": cw,
            "cost_usd": cost, "cost_per_task_usd": cost / len(eps),
            "cost_per_success_usd": cost / n_succ if n_succ else None,
            "shortlist_p50_ms": percentile(sl_lat, 50), "shortlist_p95_ms": percentile(sl_lat, 95),
            "llm_p50_ms": percentile(llm_lat, 50), "llm_p95_ms": percentile(llm_lat, 95),
            "task_time_mean_s": float(np.mean([e["total_ms"] for e in eps])) / 1000,
            "task_time_total_s": float(np.sum([e["total_ms"] for e in eps])) / 1000,
        })
    return out
