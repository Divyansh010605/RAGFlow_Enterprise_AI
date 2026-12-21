"""Typed LangGraph Supervisor with per-node retries, timeouts, fallback, Langfuse tracing, and Mermaid export."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
import logging
from pathlib import Path
import re
from typing import Callable, TypedDict
from langgraph.graph import END, START, StateGraph
from .agents import (
    AgentState,
    _STOP_WORDS,
    analyze,
    critic_check,
    evaluate,
    fallback_synthesize,
    plan,
    response,
    retrieve_parallel,
)
from .config import (
    ENABLE_LANGFUSE,
    LANGFUSE_HOST,
    LANGFUSE_PUBLIC_KEY,
    LANGFUSE_SECRET_KEY,
    WORKFLOW_MAX_RETRIES,
    WORKFLOW_NODE_TIMEOUT_SECONDS,
)

logger = logging.getLogger(__name__)


class WorkflowState(TypedDict, total=False):
    query: str
    user_id: str
    conversation_id: str | None
    history: list[dict]
    state: AgentState
    node_errors: list[str]


def get_langfuse_client():
    if not (ENABLE_LANGFUSE and LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY):
        return None
    try:
        from langfuse import Langfuse

        return Langfuse(
            public_key=LANGFUSE_PUBLIC_KEY,
            secret_key=LANGFUSE_SECRET_KEY,
            host=LANGFUSE_HOST,
        )
    except Exception as exc:
        logger.warning("Langfuse unavailable (%s) — tracing skipped.", exc)
        return None


def _run_with_guard(
    node_name: str,
    fn: Callable[[], dict],
    fallback_fn: Callable[[], dict],
    timeout_s: float = WORKFLOW_NODE_TIMEOUT_SECONDS,
    max_retries: int = WORKFLOW_MAX_RETRIES,
) -> dict:
    """Execute a graph node with bounded retries, timeout, and deterministic fallback."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(fn)
                return future.result(timeout=timeout_s)
        except (FuturesTimeout, Exception) as exc:
            last_exc = exc
            logger.warning("Workflow node '%s' attempt %d failed: %s", node_name, attempt + 1, exc)
    logger.error("Workflow node '%s' exhausted retries (%s); using fallback.", node_name, last_exc)
    return fallback_fn()


def build_workflow(checkpointer=None, timeout_s: float = WORKFLOW_NODE_TIMEOUT_SECONDS):
    if checkpointer is None:
        try:
            from langgraph.checkpoint.memory import MemorySaver

            checkpointer = MemorySaver()
        except Exception:
            checkpointer = None

    graph = StateGraph(WorkflowState)
    lf = get_langfuse_client()

    def _trace(name: str, payload: dict) -> None:
        if lf is not None:
            try:
                lf.trace(name=f"ragflow.{name}", input=payload)
            except Exception:
                pass

    def analyze_node(data: WorkflowState):
        _trace("query_analyzer", {"query": data.get("query")})
        return _run_with_guard(
            "query_analyzer",
            lambda: {
                "state": analyze(
                    AgentState(
                        query=data["query"],
                        user_id=data["user_id"],
                        history=data.get("history") or [],
                        conversation_id=data.get("conversation_id"),
                    )
                )
            },
            lambda: {
                "state": AgentState(
                    query=data["query"],
                    user_id=data["user_id"],
                    sources=["documents"],
                    history=data.get("history") or [],
                )
            },
            timeout_s=timeout_s,
        )

    def plan_node(data: WorkflowState):
        return _run_with_guard(
            "planner",
            lambda: {"state": plan(data["state"])},
            lambda: {"state": data["state"]},
            timeout_s=timeout_s,
        )

    def retrieve_node(data: WorkflowState):
        def _do():
            st = data["state"]
            st.evidence.extend(retrieve_parallel(st))
            return {"state": st}

        return _run_with_guard("retrieve", _do, lambda: {"state": data["state"]}, timeout_s=timeout_s)

    def evidence_node(data: WorkflowState):
        return _run_with_guard(
            "evidence",
            lambda: {"state": evaluate(data["state"])},
            lambda: {"state": data["state"]},
            timeout_s=timeout_s,
        )

    def retry_retrieve_node(data: WorkflowState):
        def _do():
            st = data["state"]
            st.retries += 1
            filtered_terms = [
                w for w in re.findall(r"\w+", st.query) if w.lower() not in _STOP_WORDS and len(w) > 2
            ]
            fallback_q = " ".join(filtered_terms) if filtered_terms else st.query
            new_evidence = retrieve_parallel(st, query_override=fallback_q, doc_limit=8)
            existing_ids = {e.get("chunk_id") for e in st.evidence if e.get("chunk_id")}
            for item in new_evidence:
                cid = item.get("chunk_id")
                if cid is None or cid not in existing_ids:
                    st.evidence.append(item)
                    if cid:
                        existing_ids.add(cid)
            return {"state": st}

        return _run_with_guard("retry_retrieve", _do, lambda: {"state": data["state"]}, timeout_s=timeout_s)

    def critic_node(data: WorkflowState):
        def _do():
            st = data["state"]
            if not st.answer:
                st.answer = response(st)
            st = critic_check(st)
            if st.abstained and st.evidence and st.retries < 2:
                st.retries += 1
                st.answer = response(st)
                st = critic_check(st)
            return {"state": st}

        return _run_with_guard("critic", _do, lambda: {"state": data["state"]}, timeout_s=timeout_s)

    def response_node(data: WorkflowState):
        def _do():
            st = data["state"]
            if st.abstained and st.evidence:
                st.answer = (
                    "I cannot verify enough claims in the retrieved evidence to answer confidently. "
                    "Please upload more specific documents or refine your query."
                )
            elif not st.answer:
                st.answer = response(st)
            return {"state": st}

        def _fb():
            st = data["state"]
            st.answer = fallback_synthesize(st.query, st.evidence)
            return {"state": st}

        return _run_with_guard("response", _do, _fb, timeout_s=timeout_s)

    def should_retry(data: WorkflowState) -> str:
        st = data["state"]
        if st.evaluation_score < 0.34 and st.retries == 0 and "documents" in st.sources:
            return "retry_retrieve"
        return "critic"

    graph.add_node("query_analyzer", analyze_node)
    graph.add_node("planner", plan_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("evidence", evidence_node)
    graph.add_node("retry_retrieve", retry_retrieve_node)
    graph.add_node("critic", critic_node)
    graph.add_node("response", response_node)

    graph.add_edge(START, "query_analyzer")
    graph.add_edge("query_analyzer", "planner")
    graph.add_edge("planner", "retrieve")
    graph.add_edge("retrieve", "evidence")
    graph.add_conditional_edges(
        "evidence",
        should_retry,
        {"retry_retrieve": "retry_retrieve", "critic": "critic"},
    )
    graph.add_edge("retry_retrieve", "evidence")
    graph.add_edge("critic", "response")
    graph.add_edge("response", END)

    return graph.compile(checkpointer=checkpointer) if checkpointer is not None else graph.compile()


def export_mermaid(output_path: str | Path | None = None) -> str:
    """Auto-export the compiled LangGraph topology as a Mermaid diagram."""
    compiled = get_workflow()
    mermaid = compiled.get_graph().draw_mermaid()
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(mermaid, encoding="utf-8")
    return mermaid


_compiled_workflow = None


def get_workflow():
    global _compiled_workflow
    if _compiled_workflow is None:
        _compiled_workflow = build_workflow()
    return _compiled_workflow
