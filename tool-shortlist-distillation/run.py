"""CLI entry point. Same targets as the Makefile (for Windows without make).

    python run.py data | env | test
    python run.py collect   --mode small
    python run.py train     --mode small
    python run.py benchmark --mode small [--offline-only]
    python run.py report    --mode small
    python run.py smoke | experiment-small | full
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CFG = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))


def _load_dotenv(path: Path) -> None:
    """KEY=VALUE lines from .env into os.environ (existing variables win). Never logged."""
    import os
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def out_dir(mode: str) -> Path:
    p = ROOT / "results" / mode
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------

def cmd_data(_args=None) -> None:
    from src.dataset import write_tasks
    from src.environment import save_catalog
    save_catalog(DATA / "tool_catalog.json")
    log(f"tasks written: {write_tasks(DATA)}")


def ensure_data() -> None:
    if not all((DATA / f"tasks_{s}.jsonl").exists() for s in ("train", "val", "test")):
        cmd_data()


def load_mode_tasks(mode: str):
    from src.dataset import load_tasks, subsample
    m = CFG["modes"][mode]
    return (subsample(load_tasks(DATA, "train"), m["n_train"]), subsample(load_tasks(DATA, "val"), m["n_val"]),
            subsample(load_tasks(DATA, "test"), m["n_test"]))


def make_llm():
    c = CFG["llm"]
    if c["backend"] == "anthropic":
        from src.local_llm import AnthropicBackend
        if not AnthropicBackend.available():
            return None
        b = AnthropicBackend(c["model"], c["max_tokens"], c["effort"], c["disable_thinking"])
        err = b.ping()
        if err:
            raise SystemExit(f"LLM credentials present but a test request failed: {err[:300]}")
        return b
    from src.local_llm import LocalHFBackend
    lc = CFG["local_llm"]
    return LocalHFBackend([lc["primary"], lc["fallback"]], lc["max_new_tokens"], lc["max_input_tokens"],
                          lc["allow_cpu_model"])


_EMB = None


def embedder():
    global _EMB
    if _EMB is None:
        from src.features import E5Embedder
        log(f"loading embedder {CFG['embedder']} (CPU)")
        _EMB = E5Embedder(CFG["embedder"])
    return _EMB


def cmd_env(_args=None) -> dict:
    from src.hardware import write_environment
    llm = make_llm()
    info = write_environment(ROOT / "results" / "environment.json", llm.info() if llm else None)
    log(f"environment: python {info['python']}, RAM {info['ram_total_gb']} GB "
        f"(avail {info['ram_available_gb']}), GPUs {[g.get('name') for g in info['gpus']]}, "
        f"torch {info['packages']['torch']} cuda_available={info.get('torch_cuda_available')}")
    for n in info["notes"]:
        log(n)
    return info


def cmd_test(_args=None) -> int:
    return subprocess.call([sys.executable, "-m", "pytest"], cwd=ROOT)


def estimate(mode: str, llm_ms: float = 1500.0) -> str:
    m = CFG["modes"][mode]
    steps = 3.0  # observed mean decisions per task incl. finish ~ gold length + 1
    n_arms = 5 + 4 * 2  # A, A_cached, A_native, B, C + (D, D_native, E, F) x up to 2 variants
    calls = (m["n_train"] * steps + (m["n_test"] * n_arms + CFG["warmup_tasks"]) * steps
             + 2 * m["n_test"] * 2)  # offline LLM-as-chooser (json + native)
    return (f"~{int(calls)} LLM calls x ~{llm_ms / 1000:.1f}s = ~{calls * llm_ms / 60000:.0f} min "
            f"(+ ~2-4 min CPU for embeddings/CatBoost). Remote LLM, so GPU/VRAM do not matter.")


def cmd_collect(args) -> dict | None:
    from src.benchmark import schema_token_counts
    from src.collect_traces import collect
    ensure_data()
    llm = make_llm()
    out = out_dir(args.mode)
    if llm is None:
        log("collect: no LLM credentials (ANTHROPIC_API_KEY unset) -> skipped; oracle-trained model only")
        (out / "collection.json").write_text(json.dumps({"skipped": "no LLM credentials"}), encoding="utf-8")
        return None
    train, _, _ = load_mode_tasks(args.mode)
    st, method = schema_token_counts(llm)
    (out / "schema_tokens.json").write_text(json.dumps({"method": method, "tokens": st}, indent=2), encoding="utf-8")
    log(f"collect: {len(train)} train tasks with full catalog + {llm.info().get('model')}")
    _, stats = collect(train, llm, st, out, log)
    (out / "collection.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log(f"collect: {stats}")
    return stats


def cmd_train(args) -> dict:
    from src.benchmark import train_variant
    from src.collect_traces import load_successes
    from src.train_catboost import oracle_trajectories
    ensure_data()
    out = out_dir(args.mode)
    train, val, _ = load_mode_tasks(args.mode)
    succ = load_successes(out, {t.task_id: t for t in train})
    min_ok = CFG["min_llm_successes"]
    variants: dict[str, list] = {}
    if len(succ) >= min_ok:
        variants["llm"] = succ
        primary = "llm"
    else:
        log(f"train: {len(succ)} LLM successes < {min_ok} -> training separate oracle-trained model")
        variants["oracle"] = oracle_trajectories(train)
        if len(succ) >= 10:
            variants["llm"] = succ
        primary = "oracle"
    infos = {name: train_variant(name, trajs, embedder(), val, out, CFG["max_miss_rate"], log)
             for name, trajs in variants.items()}
    # canonical file names for the primary variant
    for src_name, dst in ((f"model_{primary}.cbm", "model.cbm"), (f"calibrator_{primary}.pkl", "calibrator.pkl"),
                          (f"calibration_{primary}.json", "calibration.json"),
                          (f"fallback_policy_{primary}.json", "fallback_policy.json"),
                          (f"training_rows_{primary}.parquet", "training_rows.parquet")):
        (out / dst).write_bytes((out / src_name).read_bytes())
    meta = {"primary": primary, "variants": list(infos), "n_llm_successes": len(succ)}
    (out / "variants.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return infos


def cmd_benchmark(args) -> dict:
    from src.benchmark import (e2e, latency_suite, llm_offline_eval, load_variant, make_arms, offline_eval,
                               peak_rss_mb, schema_token_counts, summarize_e2e)
    from src.dataset import family_splits, instruction_skeleton, load_tasks
    from src.features import FeatureExtractor
    from src.hardware import write_environment
    ensure_data()
    out = out_dir(args.mode)
    train, val, test = load_mode_tasks(args.mode)
    llm = None if args.offline_only else make_llm()
    env = write_environment(out / "environment.json", llm.info() if llm else None)
    meta = json.loads((out / "variants.json").read_text(encoding="utf-8"))
    by_id = {t.task_id: t for t in train}
    emb = embedder()
    variants = {v: load_variant(v, out, emb, by_id) for v in meta["variants"]}
    base_fx = FeatureExtractor(emb, None)
    notes = []

    log("offline retrieval on test decision points")
    offline = offline_eval(test, base_fx, variants)
    log("latency benchmark")
    lat = latency_suite(test, base_fx, variants, CFG["latency"]["warmup"], CFG["latency"]["repeats"], emb)

    all_train = load_tasks(DATA, "train")
    all_test = load_tasks(DATA, "test")
    fs = family_splits()
    shared = sorted({t.template_family for t in all_train} & {t.template_family for t in all_test})
    skel_shared = sorted({instruction_skeleton(t.instruction) for t in all_train}
                         & {instruction_skeleton(t.instruction) for t in all_test})
    leakage = {"shared_families": shared, "shared_instruction_skeletons": len(skel_shared),
               "test_families": sorted(f for f, s in fs.items() if s == "test")}

    st_path = out / "schema_tokens.json"
    if st_path.exists():
        st_json = json.loads(st_path.read_text(encoding="utf-8"))
        schema_tokens, method = st_json["tokens"], st_json["method"]
    else:
        schema_tokens, method = schema_token_counts(llm)
        st_path.write_text(json.dumps({"method": method, "tokens": schema_tokens}, indent=2), encoding="utf-8")

    e2e_rows, e2e_summary, llm_off = [], [], {}
    if llm is None:
        notes.append("End-to-end arms not run: no LLM credentials or --offline-only.")
        (out / "raw_benchmark.jsonl").write_text("", encoding="utf-8")
    else:
        log("offline: LLM as tool chooser at the same test decision points")
        llm_off = llm_offline_eval(test, llm, CFG["llm"], log)
        with open(out / "llm_offline_records.jsonl", "w", encoding="utf-8") as fh:
            for k, v in llm_off.items():
                for r in v.pop("records"):
                    fh.write(json.dumps({"mode": k, **r}, ensure_ascii=False) + "\n")
        arms = make_arms(base_fx, variants, CFG["arms"])
        log(f"end-to-end: {len(arms)} arms x {len(test)} test tasks; {estimate(args.mode)}")
        e2e_rows = e2e(arms, test, val[: CFG["warmup_tasks"]], llm, schema_tokens, out / "raw_benchmark.jsonl", log)
        e2e_summary = summarize_e2e(e2e_rows, CFG["llm"])

    col_p = out / "collection.json"
    col = json.loads(col_p.read_text(encoding="utf-8")) if col_p.exists() else None
    if col and "skipped" in col:
        col = None
    vinfo = {v: json.loads((out / f"train_info_{v}.json").read_text(encoding="utf-8")) for v in meta["variants"]}
    summary = {
        "mode": args.mode, "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "environment": env, "schema_token_method": method, "collection": col,
        "primary_variant": meta["primary"], "variants": vinfo, "offline": offline, "llm_offline": llm_off,
        "latency": lat,
        "e2e": e2e_summary, "leakage": leakage, "peak_rss_mb": peak_rss_mb(), "notes": notes,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        rows = [{"section": "offline", "name": k, **{kk: vv for kk, vv in v.items() if not isinstance(vv, dict)}}
                for k, v in offline.items()]
        rows += [{"section": "e2e", "name": r["arm"], **r} for r in e2e_summary]
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    log(f"benchmark done -> {(out / 'summary.json').relative_to(ROOT).as_posix()}")
    return summary


def cmd_rerun_arms(args) -> None:
    """Re-run only the e2e arms whose name contains ``--arms`` substrings; merge into existing results."""
    from src.benchmark import e2e, load_variant, make_arms, summarize_e2e
    from src.features import FeatureExtractor
    out = out_dir(args.mode)
    train, val, test = load_mode_tasks(args.mode)
    llm = make_llm()
    meta = json.loads((out / "variants.json").read_text(encoding="utf-8"))
    emb = embedder()
    variants = {v: load_variant(v, out, emb, {t.task_id: t for t in train}) for v in meta["variants"]}
    keys = args.arms.split(",")
    arms = {k: v for k, v in make_arms(FeatureExtractor(emb, None), variants, CFG["arms"]).items()
            if any(s in k for s in keys)}
    log(f"re-running arms: {list(arms)}")
    st = json.loads((out / "schema_tokens.json").read_text(encoding="utf-8"))["tokens"]
    new_rows = e2e(arms, test, val[: CFG["warmup_tasks"]], llm, st, out / "raw_rerun.jsonl", log)
    old = [json.loads(l) for l in (out / "raw_benchmark.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    (out / "raw_benchmark_before_rerun.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in old) + "\n", encoding="utf-8")
    rows = [r for r in old if r["arm"] not in arms] + new_rows
    order = list(dict.fromkeys(r["arm"] for r in old))
    rows.sort(key=lambda r: order.index(r["arm"]) if r["arm"] in order else len(order))
    (out / "raw_benchmark.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False, default=float)
                                                       for r in rows) + "\n", encoding="utf-8")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    summary["e2e"] = summarize_e2e(rows, CFG["llm"])
    if "native" in keys:
        from src.benchmark import llm_offline_eval
        log("offline: re-running native LLM chooser")
        lo = llm_offline_eval(test, llm, CFG["llm"], log, modes=("native",))
        recs_path = out / "llm_offline_records.jsonl"
        kept = [l for l in recs_path.read_text(encoding="utf-8").splitlines() if l.strip() and '"llm_native' not in l]
        for k, v in lo.items():
            kept += [json.dumps({"mode": k, **r}, ensure_ascii=False) for r in v.pop("records")]
            summary["llm_offline"][k] = v
        recs_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    summary.setdefault("notes", []).append(
        f"Arms {list(arms)} re-run after fixing native protocol (plain-text end_turn = finish).")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")


def cmd_local_llm(args) -> None:
    """Local tool-calling LLM via Ollama (no training): offline chooser + selected e2e arms, with GPU sampling."""
    from src.benchmark import e2e, llm_offline_eval, load_variant, make_arms, summarize_e2e
    from src.features import FeatureExtractor
    from src.local_llm import GpuSampler, OllamaBackend
    out = out_dir(args.mode)
    train, val, test = load_mode_tasks(args.mode)
    llm = OllamaBackend(args.model)
    sub = out / f"local_{args.model.replace(':', '_').replace('/', '_')}"
    sub.mkdir(exist_ok=True)
    meta = json.loads((out / "variants.json").read_text(encoding="utf-8"))
    emb = embedder()
    variants = {v: load_variant(v, out, emb, {t.task_id: t for t in train}) for v in meta["variants"]}
    base_fx = FeatureExtractor(emb, None)
    keys = args.arms.split(",")
    arms = {k: v for k, v in make_arms(base_fx, variants, CFG["arms"]).items() if k in keys}
    st = json.loads((out / "schema_tokens.json").read_text(encoding="utf-8"))["tokens"]
    zero = {"price_input": 0.0, "price_output": 0.0, "price_cache_read": 0.0, "price_cache_write": 0.0}
    for t in test:  # warm feature caches so shortlist latency is not cold-start
        for fx, *_ in variants.values():
            fx.task_context(t.instruction)
    log(f"local LLM {args.model}: offline chooser + arms {list(arms)} on {len(test)} test tasks")
    # unload every Ollama model so the VRAM baseline excludes them
    ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout.splitlines()[1:]
    for line in ps:
        if line.split():
            subprocess.run(["ollama", "stop", line.split()[0]], capture_output=True)
    with GpuSampler() as g_off:
        lo = llm_offline_eval(test, llm, zero, log)
    ollama_ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
    with open(sub / "llm_offline_records.jsonl", "w", encoding="utf-8") as fh:
        for k, v in lo.items():
            for r in v.pop("records"):
                fh.write(json.dumps({"mode": k, **r}, ensure_ascii=False) + "\n")
    gpu_arms = {}
    rows = []
    for name, arm in arms.items():
        with GpuSampler() as g:
            rows += e2e({name: arm}, test, val[: CFG["warmup_tasks"]] if not rows else [], llm, st,
                        sub / f"raw_{name.replace('[', '_').replace(']', '')}.jsonl", log)
        gpu_arms[name] = g.summary()
    summ = summarize_e2e(rows, zero)
    for r in summ:
        gs = gpu_arms.get(r["arm"], {})
        r["gpu"] = gs
        r["energy_wh_per_task"] = gs.get("energy_wh_estimate", 0) / max(r["n_tasks"], 1) if gs else None
    res = {"model": args.model, "backend": llm.info(), "llm_offline": lo, "gpu_offline": g_off.summary(),
           "ollama_ps": ollama_ps, "e2e": summ}
    log(f"  ollama ps: {ollama_ps.strip().splitlines()[-1] if ollama_ps.strip() else 'n/a'}")
    (sub / "summary.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    for k, m in lo.items():
        log(f"  {k}: tool {m['tool_top1']:.3f} action {m['action_accuracy']:.3f} parse_fail {m['parse_failure_rate']:.3f} "
            f"p50 {m['latency_p50_ms']:.0f} ms")
    for r in summ:
        gs = r["gpu"]
        log(f"  {r['arm']}: success {r['success_rate']:.2f} steps {r['mean_tool_steps']:.2f} "
            f"in_tok/call {r['mean_input_tokens_per_call']:.0f} llm p50/p95 {r['llm_p50_ms']:.0f}/{r['llm_p95_ms']:.0f} ms "
            f"task {r['task_time_mean_s']:.2f}s parse_err {r['parse_error_rate']:.2f} "
            f"peakVRAM {gs.get('peak_vram_mib')} MiB (+{gs.get('peak_vram_delta_mib')}) util {gs.get('mean_gpu_util_pct', 0):.0f}% "
            f"E/task {r['energy_wh_per_task'] or 0:.3f} Wh")


def cmd_report(args) -> None:
    from src.report import write_report
    out = out_dir(args.mode)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    text = write_report(summary, out / "report.md")
    print(text)


def pipeline(mode: str, offline_only: bool = False) -> int:
    ns = argparse.Namespace(mode=mode, offline_only=offline_only)
    ensure_data()
    cmd_env()
    if mode != "smoke":
        smoke_ok = (ROOT / "results" / "smoke" / "summary.json").exists()
        if not smoke_ok:
            log("smoke results missing -> running smoke first")
            if pipeline("smoke", offline_only) != 0:
                log("smoke failed -> not running the more expensive benchmark")
                return 1
    llm = None if offline_only else make_llm()
    log(f"[{mode}] estimate: {estimate(mode)}" if llm else f"[{mode}] no LLM -> offline-only run")
    if llm is not None:
        cmd_collect(ns)
    cmd_train(ns)
    summary = cmd_benchmark(ns)
    cmd_report(ns)
    if mode == "smoke" and summary["e2e"]:
        a = next((r for r in summary["e2e"] if r["arm"] == "A_full"), None)
        if a and a["api_error_episodes"] == a["n_tasks"]:
            log("smoke: every A_full episode hit an API error")
            return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "env", "test", "collect", "train", "benchmark", "report", "smoke",
                                    "experiment-small", "full", "rerun-arms", "local-llm"])
    ap.add_argument("--arms", default="native")
    ap.add_argument("--model", default="qwen3:1.7b")
    ap.add_argument("--mode", default="small", choices=list(CFG["modes"]))
    ap.add_argument("--offline-only", action="store_true")
    a = ap.parse_args()
    if a.cmd == "data":
        cmd_data()
    elif a.cmd == "env":
        cmd_env()
    elif a.cmd == "test":
        return cmd_test()
    elif a.cmd == "collect":
        cmd_collect(a)
    elif a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "benchmark":
        cmd_benchmark(a)
    elif a.cmd == "report":
        cmd_report(a)
    elif a.cmd == "local-llm":
        cmd_local_llm(a)
    elif a.cmd == "rerun-arms":
        cmd_rerun_arms(a)
        cmd_report(a)
    elif a.cmd == "smoke":
        return pipeline("smoke", a.offline_only)
    elif a.cmd == "experiment-small":
        return pipeline("small", a.offline_only)
    elif a.cmd == "full":
        return pipeline("full", a.offline_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
