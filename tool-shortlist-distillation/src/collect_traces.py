"""Run training tasks with the full catalog + LLM and keep only successful trajectories."""
from __future__ import annotations

import json
from pathlib import Path

from .agent import full_catalog, run_episode
from .local_llm import LLMBackend
from .schemas import Task
from .train_catboost import ExecTrajectory


def collect(tasks: list[Task], llm: LLMBackend, schema_tokens: dict[str, int], out_dir: Path,
            log=print) -> tuple[list[ExecTrajectory], dict]:
    ok_f = open(out_dir / "traces_success.jsonl", "w", encoding="utf-8")
    bad_f = open(out_dir / "traces_failed.jsonl", "w", encoding="utf-8")
    successes: list[ExecTrajectory] = []
    n_fail = 0
    try:
        for i, t in enumerate(tasks):
            ep = run_episode(t, llm, full_catalog, schema_tokens)
            ep["instruction"] = t.instruction
            if ep["success"]:
                clean = [{"tool": e["tool"], "arguments": e["arguments"]} for e in ep["executed"] if e["ok"]]
                ep["clean_calls"] = clean
                successes.append(ExecTrajectory(t, clean, "llm"))
                ok_f.write(json.dumps(ep, ensure_ascii=False) + "\n")
            else:
                n_fail += 1
                bad_f.write(json.dumps(ep, ensure_ascii=False) + "\n")
            if (i + 1) % 10 == 0 or i + 1 == len(tasks):
                log(f"  collect {i + 1}/{len(tasks)}: success={len(successes)} failed={n_fail}")
    finally:
        ok_f.close()
        bad_f.close()
    return successes, {"n_tasks": len(tasks), "n_success": len(successes), "n_failed": n_fail}


def load_successes(out_dir: Path, tasks_by_id: dict[str, Task]) -> list[ExecTrajectory]:
    p = out_dir / "traces_success.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ep = json.loads(line)
            if ep["task_id"] in tasks_by_id:
                out.append(ExecTrajectory(tasks_by_id[ep["task_id"]], ep["clean_calls"], "llm"))
    return out
