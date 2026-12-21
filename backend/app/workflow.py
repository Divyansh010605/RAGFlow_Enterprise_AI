"""LangGraph definition for the unified agentic execution pipeline."""
import re
from typing import TypedDict
from langgraph.graph import END, START, StateGraph
from .agents import (
    AgentState,
    _STOP_WORDS,
    analyze,
    critic_check,
    evaluate,
    plan,
    response,
    retrieve_parallel,
)


class WorkflowState(TypedDict, total=False):
    query: str
    user_id: str
    conversation_id: str | None
    history: list[dict]
    state: AgentState


def build_workflow(checkpointer=None):
    if checkpointer is None:
        try:
            from langgraph.checkpoint.memory import MemorySaver

            checkpointer = MemorySaver()
        except Exception:
            checkpointer = None

    graph = StateGraph(WorkflowState)

    def analyze_node(data: WorkflowState):
        st = AgentState(
            query=data["query"],
            user_id=data["user_id"],
            history=data.get("history") or [],
            conversation_id=data.get("conversation_id"),
        )
        return {"state": analyze(st)}

    def plan_node(data: WorkflowState):
        return {"state": plan(data["state"])}

    def retrieve_node(data: WorkflowState):
        st = data["state"]
        st.evidence.extend(retrieve_parallel(st))
        return {"state": st}

    def evidence_node(data: WorkflowState):
        return {"state": evaluate(data["state"])}

    def retry_retrieve_node(data: WorkflowState):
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

    def critic_node(data: WorkflowState):
        st = data["state"]
        # Generate candidate answer before claim verification
        if not st.answer:
            st.answer = response(st)
        st = critic_check(st)
        # One stricter retry if claim support is below threshold
        if st.abstained and st.evidence and st.retries < 2:
            st.retries += 1
            st.answer = response(st)
            st = critic_check(st)
        return {"state": st}

    def response_node(data: WorkflowState):
        st = data["state"]
        if st.abstained and st.evidence:
            st.answer = (
                "I cannot verify enough claims in the retrieved evidence to answer confidently. "
                "Please upload more specific documents or refine your query."
            )
        elif not st.answer:
            st.answer = response(st)
        return {"state": st}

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


_compiled_workflow = None


def get_workflow():
    global _compiled_workflow
    if _compiled_workflow is None:
        _compiled_workflow = build_workflow()
    return _compiled_workflow
