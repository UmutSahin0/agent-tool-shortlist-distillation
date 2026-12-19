import numpy as np
import pytest

from src.agent import ShortlistResult, run_episode
from src.calibrate import Calibrator
from src.environment import CATALOG, TOOLS
from src.features import FeatureExtractor, HashEmbedder
from src.local_llm import ScriptedBackend, load_with_fallback, parse_decision
from src.shortlist import CatBoostShortlister


class FakeRanker:
    def __init__(self, peaked: bool):
        self.peaked = peaked

    def predict_raw(self, rows):
        n = len(rows)
        if not self.peaked:
            return np.full(n, 0.05)
        p = np.full(n, 0.001)
        p[0] = 0.99
        return p


POLICY = {"adaptive": {"tau": 0.9, "h_max": 0.8}, "top1": {"p1": 0.8, "margin": 0.3, "entropy": 0.9}}


@pytest.fixture(scope="module")
def fx():
    return FeatureExtractor(HashEmbedder(), None)


def test_low_confidence_falls_back_to_full_catalog(fx):
    sl = CatBoostShortlister(fx, FakeRanker(peaked=False), Calibrator("identity"), "top1", policy=POLICY)
    r = sl("bir sey yap", [], set())
    assert r.fallback is True and len(r.tools) == len(CATALOG)


def test_high_confidence_goes_direct(fx):
    sl = CatBoostShortlister(fx, FakeRanker(peaked=True), Calibrator("identity"), "top1", policy=POLICY)
    r = sl("bir sey yap", [], set())
    assert r.fallback is False and len(r.tools) == 1


def test_adaptive_uses_full_when_uncertain(fx):
    flat = CatBoostShortlister(fx, FakeRanker(False), Calibrator("identity"), "adaptive", policy=POLICY)
    peak = CatBoostShortlister(fx, FakeRanker(True), Calibrator("identity"), "adaptive", policy=POLICY)
    assert len(flat("x", [], set()).tools) == len(CATALOG)
    assert len(peak("x", [], set()).tools) == 3


class FakeOOM(RuntimeError):
    pass


def test_oom_switches_to_smaller_model():
    loaded = []

    def loader(mid, device):
        loaded.append((mid, device))
        if mid == "Qwen/Qwen3-4B":
            raise FakeOOM("CUDA out of memory. Tried to allocate 2.00 GiB")
        return "tok", "model"

    r = load_with_fallback(["Qwen/Qwen3-4B", "Qwen/Qwen3-1.7B"], loader, cuda_available=True)
    assert r.model_id == "Qwen/Qwen3-1.7B" and r.device == "cuda"
    assert [e["status"] for e in r.events] == ["oom", "loaded"]
    assert loaded == [("Qwen/Qwen3-4B", "cuda"), ("Qwen/Qwen3-1.7B", "cuda")]


def test_no_cpu_model_without_flag():
    def loader(mid, device):
        if device == "cuda":
            raise FakeOOM("out of memory")
        return "tok", "model"

    with pytest.raises(RuntimeError):
        load_with_fallback(["a", "b"], loader, cuda_available=True, allow_cpu_model=False)
    r = load_with_fallback(["a", "b"], loader, cuda_available=True, allow_cpu_model=True)
    assert r.device == "cpu" and r.model_id == "b"


def test_non_oom_error_is_not_swallowed():
    def loader(mid, device):
        raise ValueError("bad config")

    with pytest.raises(ValueError):
        load_with_fallback(["a"], loader, cuda_available=True)


def test_empty_shortlist_is_handled(by_family):
    t = by_family["wx_current"][0]
    empty = lambda *a: ShortlistResult(tools=[])  # noqa: E731
    llm = ScriptedBackend(['{"tool": "finish", "arguments": {}}'])
    ep = run_episode(t, llm, empty, {})
    assert ep["status"] == "finished"
    assert ep["calls"][0]["shortlist_size"] == len(TOOLS) and ep["calls"][0]["fallback"] is True


def test_broken_json_twice_fails_task(by_family):
    t = by_family["wx_current"][0]
    llm = ScriptedBackend(["not json at all", "{still broken"])
    ep = run_episode(t, llm, lambda *a: ShortlistResult(tools=list(TOOLS)), {})
    assert ep["status"] == "parse_failure" and not ep["success"]
    assert len(llm.calls) == 2 and "could not be parsed" in llm.calls[1][1]


def test_broken_json_repaired_once(by_family):
    t = by_family["wx_current"][0]
    city = t.gold_sequence[0].arguments["city"]
    llm = ScriptedBackend(["oops", f'{{"tool": "get_weather", "arguments": {{"city": "{city}"}}}}',
                           '{"tool": "finish", "arguments": {}}'])
    ep = run_episode(t, llm, lambda *a: ShortlistResult(tools=list(TOOLS)), {})
    assert ep["success"] and ep["calls"][0]["parse_error_first"] is True


def test_tool_outside_shortlist_is_rejected(by_family):
    t = by_family["wx_current"][0]
    city = t.gold_sequence[0].arguments["city"]
    llm = ScriptedBackend([f'{{"tool": "get_weather", "arguments": {{"city": "{city}"}}}}',
                           '{"tool": "finish", "arguments": {}}'])
    ep = run_episode(t, llm, lambda *a: ShortlistResult(tools=["calculate"]), {})
    assert not ep["success"] and ep["executed"][0]["error"]


def test_native_episode_uses_tool_result_turns(by_family):
    t = by_family["ecom_cancel_refund"][0]
    import json as _j
    outs = [_j.dumps({"tool": g.tool, "arguments": g.arguments}) for g in t.gold_sequence]
    outs.append("All done, the order is cancelled and refunded.")  # plain-text end of turn = finish
    llm = ScriptedBackend(outs)
    ep = run_episode(t, llm, lambda *a: ShortlistResult(tools=list(TOOLS)), {}, native=True)
    assert ep["success"] and ep["status"] == "finished"
    assert "tool_result" in llm.calls[-1][1]  # last request carried real tool_result blocks


def test_ollama_message_conversion():
    from src.local_llm import to_ollama_messages
    msgs = [{"role": "user", "content": "Task: x"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "get_weather",
                                               "input": {"city": "Ankara"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "{\"temp_c\": 5}"},
                                         {"type": "text", "text": "repair hint"}]}]
    out = to_ollama_messages("sys", msgs)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool", "user"]
    assert out[2]["tool_calls"][0]["function"] == {"name": "get_weather", "arguments": {"city": "Ankara"}}


@pytest.mark.parametrize("text,ok", [
    ('{"tool": "get_weather", "arguments": {"city": "Ankara"}, "reason": "r"}', True),
    ('```json\n{"tool": "finish", "arguments": {}}\n```', True),
    ('Sure! {"tool": "x", "arguments": {"a": "}"}} trailing', True),
    ('{"tool": 5}', False), ('{"arguments": {}}', False), ('{"tool": "a", "arguments": [1]}', False),
    ("", False), (None, False), ("{", False),
])
def test_parse_decision(text, ok):
    assert (parse_decision(text) is not None) == ok
