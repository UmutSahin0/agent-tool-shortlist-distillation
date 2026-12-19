"""LLM backends.

* ``AnthropicBackend`` - remote Claude (default: claude-haiku-5-5). Used because
  the local GPU was not available. Only synthetic task data is sent.
* ``LocalHFBackend`` - the original spec: Qwen3-4B NF4 on GPU, falling back to
  Qwen3-1.7B on CUDA OOM. Needs the ``local-gpu`` extra; not used by default.
* ``ScriptedBackend`` - returns canned outputs; used only in unit tests.

All backends return an ``LLMResponse`` with token counts and latency.
"""
from __future__ import annotations

import gc
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .schemas import LLMDecision


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_ms: float = 0.0
    error: Optional[str] = None
    raw_content: Optional[list] = None   # native mode: assistant content blocks, replayed unchanged
    tool_use_id: Optional[str] = None


class LLMBackend:
    name = "base"

    def generate(self, system: str, user: str, cache_system: bool = False,
                 tools: Optional[list[str]] = None, messages: Optional[list] = None) -> LLMResponse:
        """``tools`` set -> native tool calling; the response text is the tool call as JSON.
        ``messages`` (native only) replaces the single ``user`` turn with a full conversation."""
        raise NotImplementedError

    def count_tokens(self, system: str, user: str) -> Optional[int]:
        return None

    def info(self) -> dict[str, Any]:
        return {"backend": self.name}


# ---------------------------------------------------------------------------
# JSON decision parsing
# ---------------------------------------------------------------------------

def parse_decision(text: Optional[str]) -> Optional[LLMDecision]:
    """Parse the first JSON object in ``text`` into an LLMDecision; None if invalid."""
    if not text or not isinstance(text, str):
        return None
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    start = s.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(s[start:i + 1])
                except json.JSONDecodeError:
                    return None
                if not isinstance(obj, dict) or not isinstance(obj.get("tool"), str):
                    return None
                args = obj.get("arguments", {})
                if args is None:
                    args = {}
                if not isinstance(args, dict):
                    return None
                return LLMDecision(tool=obj["tool"].strip(), arguments=args, reason=str(obj.get("reason", ""))[:300])
    return None


# ---------------------------------------------------------------------------
# Anthropic (remote)
# ---------------------------------------------------------------------------

class AnthropicBackend(LLMBackend):
    name = "anthropic"

    def __init__(self, model: str = "claude-haiku-5-5", max_tokens: int = 300, effort: str = "low",
                 disable_thinking: bool = True, native_thinking: str = "adaptive", native_max_tokens: int = 2048,
                 native_effort: str = "medium"):
        import anthropic
        self._anthropic = anthropic
        # Organisation-level keys need an explicit workspace id header.
        ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
        headers = {"anthropic-workspace-id": ws} if ws else None
        self.client = anthropic.Anthropic(max_retries=6, default_headers=headers)
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.disable_thinking = disable_thinking
        # With thinking disabled the model sometimes writes the tool call as plain text instead
        # of a tool_use block (observed in smoke). Native calls therefore default to adaptive thinking.
        self.native_thinking = native_thinking
        self.native_max_tokens = native_max_tokens
        # Smoke probe (16 calls each): adaptive+medium 16/16 tool_use blocks, adaptive+low 12/16,
        # thinking disabled+low 9/16 (rest were tool calls written as plain text).
        self.native_effort = native_effort

    @staticmethod
    def available() -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))

    def _system(self, system: str, cache: bool) -> Any:
        if cache:
            return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        return system

    def _kwargs(self) -> dict:
        kw: dict[str, Any] = {"output_config": {"effort": self.effort}}
        if self.disable_thinking:
            kw["thinking"] = {"type": "disabled"}
        return kw

    @staticmethod
    def tool_defs(names: list[str]) -> list[dict]:
        from .environment import FINISH_TOOL, TOOLS
        defs = [{"name": n, "description": TOOLS[n].description, "input_schema": TOOLS[n].args_schema}
                for n in names]
        defs.append({"name": FINISH_TOOL, "description": "Call when the task is complete.",
                     "input_schema": {"type": "object", "properties": {}}})
        return defs

    def generate(self, system: str, user: str, cache_system: bool = False,
                 tools: Optional[list[str]] = None, messages: Optional[list] = None) -> LLMResponse:
        kw = self._kwargs()
        max_tokens = self.max_tokens
        if tools is not None:
            kw["tools"] = self.tool_defs(tools)
            kw["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
            if self.native_thinking == "adaptive":
                kw.pop("thinking", None)  # Haiku 5.5 default: adaptive
                max_tokens = self.native_max_tokens
            kw["output_config"] = {"effort": self.native_effort}
        t0 = time.perf_counter()
        try:
            r = self.client.messages.create(
                model=self.model, max_tokens=max_tokens, system=self._system(system, cache_system),
                messages=messages if messages is not None else [{"role": "user", "content": user}], **kw)
        except self._anthropic.APIError as e:  # network / API failure: surfaced, not hidden
            return LLMResponse(text="", latency_ms=(time.perf_counter() - t0) * 1000, error=f"{type(e).__name__}: {e}")
        dt = (time.perf_counter() - t0) * 1000
        if r.stop_reason == "refusal":
            return LLMResponse(text="", latency_ms=dt, error="refusal")
        uses = [b for b in r.content if b.type == "tool_use"]
        if uses:  # native tool call -> same JSON shape as the text protocol
            text = json.dumps({"tool": uses[0].name, "arguments": uses[0].input, "reason": "native"},
                              ensure_ascii=False)
        else:
            text = "".join(b.text for b in r.content if b.type == "text")
        u = r.usage
        return LLMResponse(text=text, input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                           cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
                           cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
                           latency_ms=dt,
                           raw_content=[b.model_dump(exclude_none=True) for b in r.content] if tools else None,
                           tool_use_id=uses[0].id if uses else None)

    def count_tokens(self, system: str, user: str) -> Optional[int]:
        r = self.client.messages.count_tokens(model=self.model, system=system,
                                              messages=[{"role": "user", "content": user}])
        return r.input_tokens

    def ping(self) -> Optional[str]:
        """None if a minimal request works, else the error text."""
        r = self.generate("Reply with OK.", "OK?")
        return r.error

    def info(self) -> dict[str, Any]:
        return {"backend": self.name, "model": self.model, "max_tokens": self.max_tokens,
                "effort": self.effort, "thinking": "disabled" if self.disable_thinking else "adaptive",
                "native_thinking": self.native_thinking, "native_effort": self.native_effort,
                "sdk_version": self._anthropic.__version__}


# ---------------------------------------------------------------------------
# Local Hugging Face (GPU, 4-bit) with OOM fallback
# ---------------------------------------------------------------------------

def _is_oom(e: BaseException) -> bool:
    try:
        import torch
        if isinstance(e, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    return "out of memory" in str(e).lower()


def _cleanup(*objs: Any) -> None:
    for o in objs:
        del o
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _default_hf_loader(model_id: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    if device == "cuda":
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=q, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    model.eval()
    return tok, model


@dataclass
class LoadResult:
    model_id: Optional[str]
    device: Optional[str]
    events: list[dict] = field(default_factory=list)
    tokenizer: Any = None
    model: Any = None


def load_with_fallback(candidates: list[str], loader: Callable[[str, str], tuple[Any, Any]] = _default_hf_loader,
                       cuda_available: Optional[bool] = None, allow_cpu_model: bool = False) -> LoadResult:
    """Try each model on GPU; on OOM clean up and try the next. CPU only if allowed."""
    if cuda_available is None:
        try:
            import torch
            cuda_available = torch.cuda.is_available()
        except Exception:
            cuda_available = False
    res = LoadResult(model_id=None, device=None)
    if cuda_available:
        for mid in candidates:
            tok = model = None
            try:
                tok, model = loader(mid, "cuda")
                res.model_id, res.device, res.tokenizer, res.model = mid, "cuda", tok, model
                res.events.append({"model": mid, "device": "cuda", "status": "loaded"})
                return res
            except Exception as e:  # noqa: BLE001
                if not _is_oom(e):
                    raise
                res.events.append({"model": mid, "device": "cuda", "status": "oom", "error": str(e)[:200]})
                _cleanup(tok, model)
    else:
        res.events.append({"device": "cuda", "status": "unavailable"})
    if allow_cpu_model:
        mid = candidates[-1]
        tok, model = loader(mid, "cpu")
        res.model_id, res.device, res.tokenizer, res.model = mid, "cpu", tok, model
        res.events.append({"model": mid, "device": "cpu", "status": "loaded"})
        return res
    raise RuntimeError(f"no model could be loaded on GPU and CPU fallback is disabled: {res.events}")


class LocalHFBackend(LLMBackend):
    name = "local-hf"

    def __init__(self, candidates: list[str], max_new_tokens: int = 96, max_input_tokens: int = 4096,
                 allow_cpu_model: bool = False):
        self.load = load_with_fallback(candidates, allow_cpu_model=allow_cpu_model)
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens

    def generate(self, system: str, user: str, cache_system: bool = False,
                 tools: Optional[list[str]] = None, messages: Optional[list] = None) -> LLMResponse:
        import torch
        tok, model = self.load.tokenizer, self.load.model
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(prompt, return_tensors="pt", truncation=True, max_length=self.max_input_tokens).to(model.device)
        if self.load.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        if self.load.device == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000
        new = out[0, ids["input_ids"].shape[1]:]
        return LLMResponse(text=tok.decode(new, skip_special_tokens=True), input_tokens=int(ids["input_ids"].shape[1]),
                           output_tokens=int(new.shape[0]), latency_ms=dt)

    def info(self) -> dict[str, Any]:
        return {"backend": self.name, "model": self.load.model_id, "device": self.load.device,
                "load_events": self.load.events}


# ---------------------------------------------------------------------------
# Ollama (local GPU, no training) with native tool calling
# ---------------------------------------------------------------------------

def to_ollama_messages(system: str, messages: list[dict]) -> list[dict]:
    """Convert Anthropic-style blocks (tool_use / tool_result / text) to Ollama chat messages."""
    out = [{"role": "system", "content": system}]
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c})
            continue
        if m["role"] == "assistant":
            text = "".join(b.get("text", "") for b in c if b.get("type") == "text")
            calls = [{"function": {"name": b["name"], "arguments": b.get("input", {})}}
                     for b in c if b.get("type") == "tool_use"]
            msg = {"role": "assistant", "content": text}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            for b in c:
                if b.get("type") == "tool_result":
                    out.append({"role": "tool", "content": str(b.get("content", ""))})
                elif b.get("type") == "text":
                    out.append({"role": "user", "content": b["text"]})
    return out


class OllamaBackend(LLMBackend):
    name = "ollama"

    def __init__(self, model: str = "qwen3:1.7b", host: str = "http://localhost:11434",
                 num_ctx: int = 8192, max_tokens: int = 300, think: bool = False):
        import urllib.request  # stdlib; no extra dependency
        self._url = host.rstrip("/") + "/api/chat"
        self._req = urllib.request
        self.model, self.num_ctx, self.max_tokens, self.think = model, num_ctx, max_tokens, think

    def _post(self, body: dict) -> dict:
        data = json.dumps(body).encode()
        req = self._req.Request(self._url, data=data, headers={"Content-Type": "application/json"})
        with self._req.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def generate(self, system: str, user: str, cache_system: bool = False,
                 tools: Optional[list[str]] = None, messages: Optional[list] = None) -> LLMResponse:
        msgs = to_ollama_messages(system, messages if messages is not None else [{"role": "user", "content": user}])
        body: dict[str, Any] = {"model": self.model, "messages": msgs, "stream": False, "think": self.think,
                                "options": {"temperature": 0, "num_ctx": self.num_ctx,
                                            "num_predict": self.max_tokens}}
        if tools is not None:
            body["tools"] = [{"type": "function", "function": {"name": d["name"], "description": d["description"],
                                                               "parameters": d["input_schema"]}}
                             for d in AnthropicBackend.tool_defs(tools)]
        t0 = time.perf_counter()
        try:
            r = self._post(body)
        except Exception as e:  # noqa: BLE001
            return LLMResponse(text="", latency_ms=(time.perf_counter() - t0) * 1000, error=f"{type(e).__name__}: {e}")
        dt = (time.perf_counter() - t0) * 1000
        msg = r.get("message", {})
        calls = msg.get("tool_calls") or []
        content = msg.get("content", "") or ""
        raw, tid = None, None
        if calls:
            fn = calls[0]["function"]
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            tid = f"ollama_{int(t0 * 1e6)}"
            text = json.dumps({"tool": fn["name"], "arguments": args, "reason": "native"}, ensure_ascii=False)
            raw = [{"type": "tool_use", "id": tid, "name": fn["name"], "input": args}]
        else:
            text = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
            if tools is not None:
                raw = [{"type": "text", "text": text or "(empty)"}]
        return LLMResponse(text=text, input_tokens=int(r.get("prompt_eval_count", 0)),
                           output_tokens=int(r.get("eval_count", 0)), latency_ms=dt,
                           raw_content=raw, tool_use_id=tid)

    def info(self) -> dict[str, Any]:
        return {"backend": self.name, "model": self.model, "num_ctx": self.num_ctx, "think": self.think,
                "temperature": 0}


class GpuSampler:
    """Polls nvidia-smi in a background thread: VRAM used, utilisation, power.

    Whole-GPU numbers (other processes included); energy is an estimate from
    integrated power.draw samples, not a hardware energy counter.
    """

    def __init__(self, interval_s: float = 0.5):
        import threading
        self.interval = interval_s
        self.samples: list[tuple[float, float, float, float]] = []  # t, mem_mib, util, watts
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _read(self):
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        mem, util, pw = [float(x.strip()) if x.strip() not in ("[N/A]", "N/A") else 0.0
                         for x in out.strip().splitlines()[0].split(",")]
        return mem, util, pw

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append((time.perf_counter(), *self._read()))
            except Exception:  # noqa: BLE001
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self.baseline = self._read()
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {}
        mem = [s[1] for s in self.samples]
        util = [s[2] for s in self.samples]
        energy_wh = sum(self.samples[i][3] * (self.samples[i + 1][0] - self.samples[i][0])
                        for i in range(len(self.samples) - 1)) / 3600
        return {"baseline_vram_mib": self.baseline[0], "peak_vram_mib": max(mem),
                "peak_vram_delta_mib": max(mem) - self.baseline[0], "mean_gpu_util_pct": sum(util) / len(util),
                "mean_power_w": sum(s[3] for s in self.samples) / len(self.samples),
                "energy_wh_estimate": energy_wh, "seconds": self.samples[-1][0] - self.samples[0][0],
                "note": "whole-GPU nvidia-smi samples every 0.5 s; energy integrated from power.draw (estimate)"}


# ---------------------------------------------------------------------------
# Scripted (tests only)
# ---------------------------------------------------------------------------

class ScriptedBackend(LLMBackend):
    name = "scripted"

    def __init__(self, outputs: list[str]):
        self.outputs = list(outputs)
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str, cache_system: bool = False,
                 tools: Optional[list[str]] = None, messages: Optional[list] = None) -> LLMResponse:
        if messages is not None:
            last = messages[-1]["content"]
            user = last if isinstance(last, str) else json.dumps(last, ensure_ascii=False)
        self.calls.append((system, user))
        text = self.outputs.pop(0) if self.outputs else '{"tool": "finish", "arguments": {}}'
        return LLMResponse(text=text, input_tokens=len(system + user) // 4, output_tokens=len(text) // 4, latency_ms=0.1)
