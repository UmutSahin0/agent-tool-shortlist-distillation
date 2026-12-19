"""Write results/<mode>/report.md from summary.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional


def _f(v: Any, pct: bool = False, nd: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, (int,)) and not pct:
        return str(v)
    if isinstance(v, float):
        return f"{v * 100:.1f}%" if pct else f"{v:.{nd}f}"
    return str(v)


def acceptance(summary: dict) -> list[dict]:
    """Evaluate every acceptance criterion; NOT MEASURED when data is missing."""
    off = summary.get("offline", {})
    lat = summary.get("latency", {})
    e2e = {r["arm"]: r for r in summary.get("e2e", [])}
    primary = summary.get("primary_variant")
    cb = off.get(f"catboost[{primary}]", {}) if primary else {}
    out = []

    def add(name, value, ok, threshold):
        out.append({"criterion": name, "value": value, "threshold": threshold,
                    "status": "NOT MEASURED" if ok is None else ("PASS" if ok else "FAIL")})

    r9 = cb.get("recall@9")
    add("CatBoost Recall@9 (offline test)", _f(r9, True), None if r9 is None else r9 >= 0.95, ">= 95%")
    A = e2e.get("A_full")
    D = e2e.get(f"D_cb_top9[{primary}]")
    F = e2e.get(f"F_cb_top1_fallback[{primary}]")
    E = e2e.get(f"E_cb_adaptive[{primary}]")
    if A and D:
        gap = A["success_rate"] - D["success_rate"]
        add("D (CatBoost top-9) success vs A (full catalog)", f"{_f(D['success_rate'], True)} vs {_f(A['success_rate'], True)}",
            gap <= 0.03, "gap <= 3 pp")
        red = 1 - D["mean_schema_tokens"] / A["mean_schema_tokens"]
        add("Tool-schema prompt token reduction (D vs A)", _f(red, True), red >= 0.5, ">= 50%")
    else:
        add("D (CatBoost top-9) success vs A (full catalog)", "n/a", None, "gap <= 3 pp")
        add("Tool-schema prompt token reduction (D vs A)", "n/a", None, ">= 50%")
    p95 = lat.get(f"catboost[{primary}]", {}).get("p95_ms") if primary else None
    add("CatBoost shortlisting p95 latency", f"{_f(p95, nd=2)} ms", None if p95 is None else p95 < 50, "< 50 ms")
    mk_off = cb.get("adaptive_mean_k")
    mk_e2e = E["mean_shortlist_size"] if E else None
    mk = mk_e2e if mk_e2e is not None else mk_off
    add("Adaptive policy mean shortlist size", f"offline {_f(mk_off, nd=2)} / e2e {_f(mk_e2e, nd=2)}",
        None if mk is None else mk < 9, "< 9")
    ece = cb.get("top1_calibration_cal", {}).get("ece")
    add("ECE after calibration (test, top-1 confidence)", _f(ece), None if ece is None else ece <= 0.10, "<= 0.10")
    if A and F:
        gap = A["success_rate"] - F["success_rate"]
        add("F (top-1 + fallback) success vs A", f"{_f(F['success_rate'], True)} vs {_f(A['success_rate'], True)}",
            gap <= 0.02, "gap <= 2 pp")
    else:
        add("F (top-1 + fallback) success vs A", "n/a", None, "gap <= 2 pp")
    leak = summary.get("leakage", {})
    add("No train/test template leakage", f"shared families={leak.get('shared_families')}",
        None if not leak else leak.get("shared_families") == [], "0 shared families")
    return out


def write_report(summary: dict, path: Path) -> str:
    L: list[str] = []
    mode = summary.get("mode")
    L.append(f"# Tool shortlist distillation - report ({mode})\n")
    env = summary.get("environment", {})
    llm = env.get("llm") or {}
    gpus = env.get("gpus") or []
    L.append("## Setup\n")
    L.append(f"- LLM: {llm.get('backend', 'none')} / {llm.get('model', 'n/a')} "
             f"(thinking={llm.get('thinking', 'n/a')}, effort={llm.get('effort', 'n/a')})")
    L.append(f"- GPU present: {', '.join(g.get('name', '?') for g in gpus) or 'none'} - "
             "**not used** (remote LLM; CatBoost and e5 on CPU). Peak VRAM: n/a.")
    L.append(f"- Peak process RAM: {summary.get('peak_rss_mb')} MB; RAM total {env.get('ram_total_gb')} GB")
    L.append(f"- Tasks: train {summary.get('n_train')}, val {summary.get('n_val')}, test {summary.get('n_test')}")
    L.append(f"- Schema token counting: {summary.get('schema_token_method')}")
    L.append(f"- Energy per task: null (no reliable counter)\n")
    for note in summary.get("notes", []):
        L.append(f"> {note}\n")

    col = summary.get("collection")
    L.append("## Trace collection\n")
    if col:
        L.append(f"- LLM successful training trajectories: **{col['n_success']} / {col['n_tasks']}** "
                 f"(failed: {col['n_failed']})")
    else:
        L.append("- Not run (no LLM credentials). Only the oracle-trained model exists.")
    for v, info in summary.get("variants", {}).items():
        L.append(f"- Variant `{v}`: {info['n_trajectories']} trajectories, rows {info['n_rows']}, "
                 f"pos:neg {info['pos_neg_ratio']}; calibration = {info['calibration']['selected']} "
                 f"({info['calibration']['selection_reason']})")
    L.append("")

    L.append("## Offline retrieval (test, gold prefixes)\n")
    off = summary.get("offline", {})
    L.append("| method | R@3 | R@5 | R@9 | MRR | P@R | top-1 | ECE top-1 raw | ECE top-1 cal | adaptive mean k | adaptive miss | top-1 direct rate | direct miss |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, m in off.items():
        L.append(f"| {name} | {_f(m['recall@3'], True)} | {_f(m['recall@5'], True)} | {_f(m['recall@9'], True)} | "
                 f"{_f(m['mrr'])} | {_f(m['p@r'])} | {_f(m['top1'], True)} | "
                 f"{_f(m.get('top1_calibration_raw', {}).get('ece'))} | {_f(m.get('top1_calibration_cal', {}).get('ece'))} | "
                 f"{_f(m.get('adaptive_mean_k'), nd=2)} | {_f(m.get('adaptive_miss_rate'), True)} | "
                 f"{_f(m.get('top1_direct_rate'), True)} | {_f(m.get('top1_direct_miss_rate'), True)} |")
    L.append("")
    lo = summary.get("llm_offline") or {}
    if lo:
        L.append("## LLM as the tool chooser (same test decision points, full catalog)\n")
        L.append("| method | tool top-1 | action accuracy (tool+args) | parse fail | p50 / p95 ms | input tok/decision | $ / decision |")
        L.append("|---|---|---|---|---|---|---|")
        for k, m in lo.items():
            L.append(f"| {k} | {_f(m['tool_top1'], True)} | {_f(m['action_accuracy'], True)} | "
                     f"{_f(m['parse_failure_rate'], True)} | {_f(m['latency_p50_ms'], nd=0)} / {_f(m['latency_p95_ms'], nd=0)} | "
                     f"{_f(m['mean_input_tokens'], nd=0)} | {_f(m['cost_per_decision_usd'], nd=6)} |")
        for name, m in off.items():
            if name.startswith("catboost"):
                l2 = summary.get("latency", {}).get(name, {})
                L.append(f"| {name} (CPU, no args) | {_f(m['top1'], True)} | n/a (does not produce arguments) | 0% | "
                         f"{_f(l2.get('p50_ms'), nd=2)} / {_f(l2.get('p95_ms'), nd=2)} | 0 | 0 |")
        L.append("")
    lat = summary.get("latency", {})
    if lat:
        L.append("## Shortlisting latency (CPU)\n")
        L.append("| method | p50 ms | p95 ms | n |")
        L.append("|---|---|---|---|")
        for k, v in lat.items():
            if isinstance(v, dict):
                L.append(f"| {k} | {_f(v['p50_ms'], nd=2)} | {_f(v['p95_ms'], nd=2)} | {v['n']} |")
        L.append("")

    e2e = summary.get("e2e", [])
    L.append("## End-to-end agent (test tasks)\n")
    if e2e:
        L.append("| arm | success | steps | shortlist size | schema tok/call | input tok/call | cost $ | $/success | "
                 "LLM p50/p95 ms | shortlist p95 ms | task time s | parse err | invalid tool | fallback |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in e2e:
            L.append(f"| {r['arm']} | {_f(r['success_rate'], True)} | {_f(r['mean_tool_steps'], nd=2)} | "
                     f"{_f(r['mean_shortlist_size'], nd=1)} | {_f(r['mean_schema_tokens'], nd=0)} | "
                     f"{_f(r['mean_input_tokens_per_call'], nd=0)} | {_f(r['cost_usd'], nd=4)} | "
                     f"{_f(r['cost_per_success_usd'], nd=5)} | {_f(r['llm_p50_ms'], nd=0)}/{_f(r['llm_p95_ms'], nd=0)} | "
                     f"{_f(r['shortlist_p95_ms'], nd=2)} | {_f(r['task_time_mean_s'], nd=2)} | "
                     f"{_f(r['parse_error_rate'], True)} | {_f(r['invalid_tool_rate'], True)} | "
                     f"{_f(r['fallback_rate'], True)} |")
        L.append("")
        L.append("Note: `A_full_cached` caches the static full-catalog system prompt (Anthropic prompt caching). "
                 "Shortlist arms change the tool list every step and cannot reuse that cache.\n")
    else:
        L.append("Not run: no LLM credentials (`ANTHROPIC_API_KEY` unset). End-to-end success, cost and LLM latency "
                 "are **NOT MEASURED**.\n")

    L.append("## Acceptance criteria\n")
    L.append("| criterion | value | threshold | status |")
    L.append("|---|---|---|---|")
    acc = acceptance(summary)
    for a in acc:
        L.append(f"| {a['criterion']} | {a['value']} | {a['threshold']} | **{a['status']}** |")
    L.append("")
    failed = [a for a in acc if a["status"] == "FAIL"]
    unmeasured = [a for a in acc if a["status"] == "NOT MEASURED"]
    L.append("## Verdict\n")
    if failed:
        L.append("Experiment **did not pass**. Failed: " + "; ".join(a["criterion"] for a in failed) + ".")
    elif unmeasured:
        L.append("No measured criterion failed, but the experiment is **incomplete**: "
                 + "; ".join(a["criterion"] for a in unmeasured) + " not measured.")
    else:
        L.append("All acceptance criteria passed.")
    L.append("")
    L.append(_safer_option(summary))
    text = "\n".join(L) + "\n"
    path.write_text(text, encoding="utf-8")
    return text


def _safer_option(summary: dict) -> str:
    e2e = {r["arm"]: r for r in summary.get("e2e", [])}
    if not e2e:
        return ("Safer option: undetermined without end-to-end runs. Until then the full catalog (A) is the safe "
                "default; offline Recall@9 indicates whether fixed top-9 would lose the correct tool.")
    best = max(e2e.values(), key=lambda r: (round(r["success_rate"], 4), -(r["cost_usd"] or 0)))
    return (f"Highest end-to-end success: `{best['arm']}` ({best['success_rate'] * 100:.1f}%, "
            f"${best['cost_usd']:.4f}). Compare against A_full before replacing the full catalog; with "
            f"only {best['n_tasks']} test tasks, 1 task = {100 / best['n_tasks']:.1f} pp.")
