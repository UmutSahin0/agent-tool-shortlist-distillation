"""Agent loop: shortlist -> LLM picks one tool as JSON -> simulator executes."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .environment import FINISH_TOOL, TOOLS, PreconditionError, SimEnv, ToolError, check_success
from .local_llm import LLMBackend, parse_decision
from .schemas import LLMDecision, StepRecord, Task

MAX_TOOL_STEPS = 8

SYSTEM_HEADER = """You are an agent operating tools in a simulated environment. Choose exactly one tool per turn.
Reply with ONLY a JSON object (no prose, no code fences):
{"tool": "<tool name>", "arguments": {<arguments>}, "reason": "<short reason>"}
When the task is completely done, reply {"tool": "finish", "arguments": {}, "reason": "<short reason>"}.
Copy ids exactly as returned by earlier tool results. Use only the tools listed below.

Available tools (one JSON schema per line):
"""

FINISH_SCHEMA = {"name": FINISH_TOOL, "description": "Call when the task is complete.",
                 "parameters": {"type": "object", "properties": {}, "required": []}}


def tools_block(names: list[str]) -> str:
    lines = [json.dumps(TOOLS[n].prompt_schema(), ensure_ascii=False) for n in names]
    lines.append(json.dumps(FINISH_SCHEMA, ensure_ascii=False))
    return "\n".join(lines)


def build_system(names: list[str]) -> str:
    return SYSTEM_HEADER + tools_block(names)


def build_user(instruction: str, history: list[StepRecord]) -> str:
    parts = [f"Task: {instruction}", "", "History:"]
    if not history:
        parts.append("(no tool called yet)")
    for h in history:
        obs = h.observation if h.ok else {"error": h.error}
        obs_s = json.dumps(obs, ensure_ascii=False)
        if len(obs_s) > 700:
            obs_s = obs_s[:700] + "...(truncated)"
        parts.append(f"{h.step + 1}. {h.tool}({json.dumps(h.arguments, ensure_ascii=False)}) -> {obs_s}")
    parts += ["", "Reply with the JSON for the next tool call."]
    return "\n".join(parts)


NATIVE_SYSTEM = """You are an agent operating tools in a simulated environment.
Call exactly one of the provided tools per turn. When the task is completely done, call the "finish" tool.
Copy ids exactly as returned by earlier tool results (shown in the history)."""

NATIVE_REPAIR_SUFFIX = ("\n\nYour previous reply did not contain a tool call:\n{bad}\n"
                        "Call exactly one of the provided tools now.")

REPAIR_SUFFIX = ("\n\nYour previous reply could not be parsed as the required JSON object:\n{bad}\n"
                 "Reply again with ONLY the JSON object {{\"tool\": ..., \"arguments\": {{...}}, \"reason\": ...}}.")


@dataclass
class ShortlistResult:
    tools: list[str]                 # tools shown to the LLM (never empty after guard)
    latency_ms: float = 0.0
    fallback: Optional[bool] = None  # True if a low-confidence fallback to full catalog happened
    confidence: Optional[dict] = None
    full: bool = False


Shortlister = Callable[[str, list[str], set[str]], ShortlistResult]


def full_catalog(_instr: str, _prefix: list[str], _kinds: set[str]) -> ShortlistResult:
    return ShortlistResult(tools=list(TOOLS), full=True)


def _obs_text(h: StepRecord) -> str:
    obs = h.observation if h.ok else {"error": h.error}
    s = json.dumps(obs, ensure_ascii=False)
    return s if len(s) <= 700 else s[:700] + "...(truncated)"


def native_messages(instruction: str, history: list[StepRecord]) -> list[dict]:
    """Real tool_use / tool_result turns built from a history (used for gold prefixes offline)."""
    msgs: list[dict] = [{"role": "user", "content": f"Task: {instruction}"}]
    for h in history:
        tid = f"toolu_hist_{h.step}"
        msgs.append({"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": h.tool,
                                                        "input": h.arguments}]})
        msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid,
                                                   "content": _obs_text(h), "is_error": not h.ok}]})
    return msgs


def _strip_stale_thinking(msgs: list[dict], tools: list[str]) -> list[dict]:
    """Thinking blocks are bound to the tool list they were produced with. When a shortlist
    changes the tool list, the API rejects old blocks (400 'Invalid signature in thinking
    block'); the documented fix is to remove them. Messages tagged with the tool list
    they were created under (``_tools``) keep their thinking only if the list is unchanged."""
    out = []
    for m in msgs:
        m = {k: v for k, v in m.items()}
        made_with = m.pop("_tools", None)
        if (m["role"] == "assistant" and made_with is not None and made_with != list(tools)
                and isinstance(m["content"], list)):
            m["content"] = [b for b in m["content"] if b.get("type") not in ("thinking", "redacted_thinking")]
        out.append(m)
    return out


def _with_repair(msgs: list[dict], text: str) -> list[dict]:
    out = [dict(m) for m in msgs]
    last = out[-1]["content"]
    blocks = [{"type": "text", "text": last}] if isinstance(last, str) else list(last)
    out[-1]["content"] = blocks + [{"type": "text", "text": text}]
    return out


def decide(llm: LLMBackend, instruction: str, history: list[StepRecord], tools: list[str],
           native: bool = False, cache_system: bool = False, messages: list[dict] | None = None):
    """One decision: LLM call + at most one repair. Returns (decision|None, responses, repaired).

    JSON mode: tool schemas and history are text in the prompt; the reply must be JSON.
    Native mode: tools go through the API ``tools`` parameter and history is a real
    tool_use/tool_result conversation. A plain-text end of turn means "done"; a tool call
    written as text ({"name": ...}) is an error and gets one repair attempt.
    """
    if not native:
        system, user = build_system(tools), build_user(instruction, history)
        resp = llm.generate(system, user, cache_system=cache_system)
        if resp.error:
            return None, [resp], False
        dec = parse_decision(resp.text)
        if dec is not None:
            return dec, [resp], False
        resp2 = llm.generate(system, user + REPAIR_SUFFIX.format(bad=resp.text[:300]), cache_system=cache_system)
        return (None if resp2.error else parse_decision(resp2.text)), [resp, resp2], True

    msgs = messages if messages is not None else native_messages(instruction, history)
    msgs = _strip_stale_thinking(msgs, tools)
    resp = llm.generate(NATIVE_SYSTEM, "", tools=tools, messages=msgs)
    if resp.error:
        return None, [resp], False
    dec = parse_decision(resp.text)
    if dec is not None and (resp.tool_use_id or resp.raw_content is None):
        return dec, [resp], False
    if dec is None and resp.text.strip() and "{" not in resp.text:
        return LLMDecision(tool=FINISH_TOOL, reason="native text end_turn"), [resp], False
    resp2 = llm.generate(NATIVE_SYSTEM, "", tools=tools,
                         messages=_with_repair(msgs, NATIVE_REPAIR_SUFFIX.format(bad=resp.text[:300])))
    if resp2.error:
        return None, [resp, resp2], True
    dec2 = parse_decision(resp2.text) if (resp2.tool_use_id or resp2.raw_content is None) else None
    if dec2 is None and resp2.text.strip() and "{" not in resp2.text:
        dec2 = LLMDecision(tool=FINISH_TOOL, reason="native text end_turn")
    return dec2, [resp, resp2], True


def run_episode(task: Task, llm: LLMBackend, shortlister: Shortlister, schema_tokens: dict[str, int],
                cache_system: bool = False, max_steps: int = MAX_TOOL_STEPS, native: bool = False) -> dict[str, Any]:
    env = SimEnv(task.initial_state)
    history: list[StepRecord] = []
    calls: list[dict] = []
    status = "max_steps"
    native_msgs: list[dict] = [{"role": "user", "content": f"Task: {task.instruction}"}]
    t_start = time.perf_counter()
    while len(history) < max_steps:
        prefix = [h.tool for h in history if h.ok]
        sl = shortlister(task.instruction, prefix, env.fact_kinds())
        tools = [t for t in sl.tools if t in TOOLS]
        if not tools:  # empty shortlist guard: never send an empty tool list
            tools, sl.fallback, sl.full = list(TOOLS), True, True
        dec, rec_calls, repaired = decide(llm, task.instruction, history, tools, native, cache_system,
                                          messages=native_msgs if native else None)
        log = _call_log(len(history), sl, tools, rec_calls, schema_tokens, dec, repaired, dec is None)
        calls.append(log)
        if dec is None:
            status = "api_error" if any(r.error for r in rec_calls) else "parse_failure"
            break
        if dec.tool == FINISH_TOOL:
            status = "finished"
            break
        rec = StepRecord(step=len(history), tool=dec.tool, arguments=dec.arguments, shortlist=tools,
                         shortlist_size=len(tools), fallback=sl.fallback, confidence=sl.confidence)
        if dec.tool not in tools:
            rec.invalid_tool = True
            rec.error = f"tool '{dec.tool}' is not available"
        else:
            try:
                rec.observation = env.call(dec.tool, dec.arguments)
                rec.ok = True
            except PreconditionError as e:
                rec.error = str(e)
            except ToolError as e:
                rec.error = str(e)
        log["tool"], log["ok"], log["invalid_tool"], log["error"] = rec.tool, rec.ok, rec.invalid_tool, rec.error
        history.append(rec)
        if native:  # append-only conversation: the model's own content, then the tool result
            last = rec_calls[-1]
            tid = last.tool_use_id or f"toolu_step_{rec.step}"
            content = last.raw_content or [{"type": "tool_use", "id": tid, "name": rec.tool, "input": rec.arguments}]
            native_msgs.append({"role": "assistant", "content": content, "_tools": list(tools)})
            native_msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid,
                                                              "content": _obs_text(rec), "is_error": not rec.ok}]})
    total_ms = (time.perf_counter() - t_start) * 1000
    success, why = check_success(env.state, task.expected_final_state, task.required_reads)
    if status in ("api_error", "parse_failure"):
        success = False
    return {"task_id": task.task_id, "family": task.template_family, "success": success, "status": status,
            "why": why, "n_tool_steps": len(history), "n_ok_steps": sum(h.ok for h in history),
            "executed": [{"tool": h.tool, "arguments": h.arguments, "ok": h.ok, "error": h.error} for h in history],
            "calls": calls, "total_ms": total_ms}


def _call_log(step, sl: ShortlistResult, tools, resps, schema_tokens, dec, repaired, parse_failed) -> dict:
    return {
        "step": step, "shortlist_size": len(tools), "full": sl.full, "fallback": sl.fallback,
        "confidence": sl.confidence, "shortlist_latency_ms": sl.latency_ms,
        "schema_tokens": sum(schema_tokens.get(t, 0) for t in tools) + schema_tokens.get(FINISH_TOOL, 0),
        "llm_latency_ms": [r.latency_ms for r in resps],
        "input_tokens": sum(r.input_tokens for r in resps), "output_tokens": sum(r.output_tokens for r in resps),
        "cache_read_tokens": sum(r.cache_read_tokens for r in resps),
        "cache_write_tokens": sum(r.cache_write_tokens for r in resps),
        "n_llm_calls": len(resps), "parse_error_first": repaired, "parse_failed": parse_failed,
        "api_error": next((r.error for r in resps if r.error), None),
        "decision": dec.model_dump() if dec else None,
    }
