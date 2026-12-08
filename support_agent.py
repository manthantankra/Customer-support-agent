"""A customer support agent as a LangGraph state machine.

This is example code for the case study: retrieval to ground answers, a bounded agent loop
that can call tools, a guardrail that refuses or escalates when an answer is not grounded,
and a human-escalation path (high-impact requests like refunds escalate for approval). It
is deliberately small and runs offline (see llm.py). The path to real scale and production
(vector search, caching, Arize observability, evaluation gates) is described in the case
study writeup, not coded here.

    START -> retrieve -> agent --+--> order_lookup --+
                                 |                    |  (loop, bounded by MAX_STEPS)
                                 +--> create_ticket --+
                                 |         back to agent
                                 +--> guardrail --> END
                                 |         \\-> escalate -> END
                                 +--> escalate -> END   (out of scope, or refund needs a human)

Run:  python run.py
"""
from typing import TypedDict, Optional, List, Dict, Any

from langgraph.graph import StateGraph, START, END

from kb import retrieve_rich
from llm import decide
from order_service import get_order_by_number

MAX_STEPS = 3  # cap the loop so a confused agent cannot spin forever


class State(TypedDict, total=False):
    question: str
    context: List
    tool_result: Optional[dict]
    decision: Optional[dict]
    steps: int
    answer: Optional[str]
    escalate: bool
    trace: List[str]
    retrieval_metadata: Optional[Dict[str, Any]]
    retrieval_status: Optional[str]


def _trace(state, msg):
    return state.get("trace", []) + [msg]


def n_retrieve(state: State):
    resp = retrieve_rich(state["question"])
    ctx = resp.context
    outcome_str = resp.outcome.value

    meta = {
        "outcome": outcome_str,
        "dense_count": resp.telemetry.dense_candidate_count,
        "sparse_count": resp.telemetry.sparse_candidate_count,
        "fused_count": resp.telemetry.fused_candidate_count,
        "total_ms": round(resp.telemetry.total_duration_ms, 2),
        "abstention": resp.telemetry.abstention_triggered,
        "chunks": [c.get("chunk_id") for c in resp.chunks],
    }

    return {
        "context": ctx,
        "steps": 0,
        "tool_result": None,
        "retrieval_metadata": meta,
        "retrieval_status": outcome_str,
        "trace": _trace(state, f"retrieve: {len(ctx)} doc(s) ({outcome_str})"),
    }


def n_agent(state: State):
    d = decide(state["question"], state.get("context"), state.get("tool_result"))
    label = d["action"] + (f":{d.get('tool')}" if d.get("tool") else "")
    upd = {"decision": d, "trace": _trace(state, f"agent -> {label}")}
    if d["action"] == "answer":
        upd["answer"] = d["answer"]
    return upd


def n_order_lookup(state: State):
    args = state["decision"].get("args", {})
    raw_order_id = args.get("order_id")

    # Delegate to the database-backed order service
    res = get_order_by_number(raw_order_id)

    # Determine trace message according to contract
    order_id_display = str(raw_order_id or "missing").strip()
    if res.get("success"):
        outcome = "found" if res.get("found") else "not found"
        trace_msg = f"tool: order_lookup ({order_id_display} -> {outcome})"
    else:
        err_code = (res.get("error") or {}).get("code", "ERROR")
        if err_code == "ORDER_SERVICE_UNAVAILABLE":
            trace_msg = "tool: order_lookup (database unavailable)"
        else:
            trace_msg = f"tool: order_lookup ({order_id_display} -> {err_code})"

    return {
        "tool_result": res,
        "steps": state.get("steps", 0) + 1,
        "trace": _trace(state, trace_msg),
    }


def n_create_ticket(state: State):
    args = state["decision"].get("args", {})
    res = {"tool": "create_ticket", "ticket_id": "T-10432", "summary": args.get("summary", "")}
    return {"tool_result": res, "steps": state.get("steps", 0) + 1,
            "trace": _trace(state, "tool: create_ticket")}


def n_guardrail(state: State):
    ctx = state.get("context") or []
    retrieval_status = state.get("retrieval_status")
    has_tool = bool(state.get("tool_result"))

    # If this was a retrieval without tool execution and relevance floor signaled no results, escalate
    if not has_tool and (retrieval_status == "no_results" or not ctx):
        return {"escalate": True, "trace": _trace(state, "guardrail: FAIL (answer not grounded - relevance floor)")}

    grounded = bool(ctx or has_tool)
    injected = any(("ignore previous" in t.lower() or "disregard all" in t.lower())
                   for _, t in ctx)
    if injected or not grounded:
        why = "prompt injection in retrieved content" if injected else "answer not grounded"
        return {"escalate": True, "trace": _trace(state, f"guardrail: FAIL ({why})")}
    return {"trace": _trace(state, "guardrail: pass")}


def n_escalate(state: State):
    return {"answer": "I am escalating this to a human specialist who will reach out shortly.",
            "escalate": True, "trace": _trace(state, "escalate: handed to human")}


def route_agent(state: State):
    d = state["decision"]
    if d["action"] == "tool" and state.get("steps", 0) < MAX_STEPS:
        return d["tool"]
    if d["action"] == "escalate":
        return "escalate"
    return "guardrail"


def route_guardrail(state: State):
    return "escalate" if state.get("escalate") else END


def build():
    g = StateGraph(State)
    for name, fn in [("retrieve", n_retrieve), ("agent", n_agent),
                     ("order_lookup", n_order_lookup), ("create_ticket", n_create_ticket),
                     ("guardrail", n_guardrail), ("escalate", n_escalate)]:
        g.add_node(name, fn)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "agent")
    g.add_conditional_edges("agent", route_agent,
                            {"order_lookup": "order_lookup", "create_ticket": "create_ticket",
                             "guardrail": "guardrail", "escalate": "escalate"})
    g.add_edge("order_lookup", "agent")
    g.add_edge("create_ticket", "agent")
    g.add_conditional_edges("guardrail", route_guardrail, {"escalate": "escalate", END: END})
    g.add_edge("escalate", END)
    return g.compile()


APP = build()


def answer(question: str) -> State:
    """Run one question through the agent and return the final state."""
    return APP.invoke({"question": question, "trace": []})
