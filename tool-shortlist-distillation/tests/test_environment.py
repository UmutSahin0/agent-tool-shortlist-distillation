import json

import pytest

from src.agent import full_catalog, run_episode
from src.environment import (CATALOG, DOMAINS, PreconditionError, SimEnv, ToolError, check_success,
                             state_signature)
from src.local_llm import ScriptedBackend


def test_catalog_shape():
    assert len(CATALOG) >= 50
    assert set(DOMAINS) == {"email", "calendar", "files", "ecommerce", "account", "travel", "notes", "music",
                            "weather", "calculator"}
    for t in CATALOG:
        assert t.name and t.description and t.domain and t.args_schema["type"] == "object"
        assert set(t.required_args) <= set(t.args_schema["properties"])
        assert all(n in {x.name for x in CATALOG} for n in t.next_tools)


def test_cancel_refund_transition(by_family):
    t = by_family["ecom_cancel_refund"][0]
    env = SimEnv(t.initial_state)
    oid = t.gold_sequence[1].arguments["order_id"]
    for g in t.gold_sequence:
        env.call(g.tool, g.arguments)
    assert env.state["orders"][oid]["status"] == "cancelled"
    assert env.state["payments"][oid]["refunded"] is True
    # initial state untouched (deep copy)
    assert t.initial_state["payments"][oid]["refunded"] is False


def test_all_gold_sequences_reach_expected_state(all_tasks):
    for t in all_tasks:
        env = SimEnv(t.initial_state)
        for g in t.gold_sequence:
            env.call(g.tool, g.arguments)
        ok, why = check_success(env.state, t.expected_final_state, t.required_reads)
        assert ok, (t.task_id, why)


def test_doing_nothing_fails_write_tasks(all_tasks):
    write_tasks = [t for t in all_tasks if any(g.tool in {"cancel_order", "send_email", "delete_file"}
                                               for g in t.gold_sequence)]
    assert write_tasks
    for t in write_tasks:
        ok, _ = check_success(SimEnv(t.initial_state).state, t.expected_final_state, t.required_reads)
        assert not ok


def test_read_only_task_requires_the_read(by_family):
    t = by_family["wx_current"][0]
    ok, why = check_success(SimEnv(t.initial_state).state, t.expected_final_state, t.required_reads)
    assert not ok and "missing required reads" in why


def test_wrong_precondition_rejected(by_family):
    t = by_family["ecom_cancel_refund"][0]
    oid = t.gold_sequence[1].arguments["order_id"]
    env = SimEnv(t.initial_state)
    with pytest.raises(PreconditionError):
        env.call("cancel_order", {"order_id": oid})          # order not loaded
    with pytest.raises(PreconditionError):
        env.call("get_order", {"order_id": oid})             # customer not verified
    env.call("find_customer", t.gold_sequence[0].arguments)
    env.call("get_order", {"order_id": oid})
    with pytest.raises(ToolError):
        env.call("issue_refund", {"order_id": oid})          # not cancelled yet
    env.call("cancel_order", {"order_id": oid})
    env.call("issue_refund", {"order_id": oid})


def test_delivered_order_cannot_be_cancelled(by_family):
    t = by_family["ecom_cancel_refund"][0]
    env = SimEnv(t.initial_state)
    oid = t.gold_sequence[1].arguments["order_id"]
    env.state["orders"][oid]["status"] = "delivered"
    env.call("find_customer", t.gold_sequence[0].arguments)
    env.call("get_order", {"order_id": oid})
    with pytest.raises(ToolError):
        env.call("cancel_order", {"order_id": oid})


def test_unknown_tool_and_bad_args():
    env = SimEnv({"weather": {}, "reads": []})
    with pytest.raises(ToolError):
        env.call("rm_rf", {})
    with pytest.raises(ToolError):
        env.call("get_weather", "not-a-dict")
    with pytest.raises(ToolError):
        env.call("calculate", {"expression": "__import__('os')"})


def test_free_text_does_not_affect_signature():
    a = {"outbox": [{"to": "x@y.com", "subject": "Hi", "body": "one"}]}
    b = {"outbox": [{"to": "X@y.com ", "subject": "hi", "body": "two different words"}]}
    assert state_signature(a) == state_signature(b)


def test_llm_offline_eval_scores_tool_and_action(by_family):
    from src.benchmark import llm_offline_eval
    t = by_family["ecom_cancel_refund"][0]
    gold = [json.dumps({"tool": g.tool, "arguments": g.arguments}) for g in t.gold_sequence]
    wrong_args = [json.dumps({"tool": g.tool, "arguments": {"order_id": "0000", "email": "x@y.z"}})
                  for g in t.gold_sequence]
    llm = ScriptedBackend(gold + wrong_args)  # json mode gets gold, native mode gets wrong args
    res = llm_offline_eval([t], llm, {"price_input": 0.1, "price_output": 0.5}, log=lambda *_: None)
    assert res["llm_json[full catalog]"]["tool_top1"] == 1.0
    assert res["llm_json[full catalog]"]["action_accuracy"] == 1.0
    assert res["llm_native[full catalog]"]["tool_top1"] == 1.0
    assert res["llm_native[full catalog]"]["action_accuracy"] == 0.0


def test_episode_with_gold_calls_succeeds(by_family):
    t = by_family["ecom_cancel_refund"][0]
    outs = [json.dumps({"tool": g.tool, "arguments": g.arguments, "reason": "r"}) for g in t.gold_sequence]
    outs.append('{"tool": "finish", "arguments": {}}')
    ep = run_episode(t, ScriptedBackend(outs), full_catalog, {})
    assert ep["success"] and ep["status"] == "finished" and ep["n_tool_steps"] == 4
