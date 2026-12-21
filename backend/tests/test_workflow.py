from time import sleep
from app.workflow import _run_with_guard, build_workflow, export_mermaid, get_langfuse_client


def test_mermaid_export():
    diagram = export_mermaid()
    assert "query_analyzer" in diagram
    assert "planner" in diagram
    assert "retrieve" in diagram
    assert "critic" in diagram
    assert "response" in diagram


def test_node_guard_retries_and_falls_back_on_timeout():
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("transient")
        return {"ok": True}

    res = _run_with_guard("test_node", flaky, lambda: {"ok": False}, timeout_s=2.0, max_retries=1)
    assert res == {"ok": True}
    assert attempts["n"] == 2

    def slow():
        sleep(0.3)
        return {"ok": True}

    fb = _run_with_guard("slow_node", slow, lambda: {"ok": "fallback"}, timeout_s=0.05, max_retries=0)
    assert fb == {"ok": "fallback"}


def test_langfuse_disabled_by_default():
    assert get_langfuse_client() is None
    wf = build_workflow()
    out = wf.invoke(
        {"query": "What is the highest sales revenue?", "user_id": "u-wf", "history": []},
        config={"configurable": {"thread_id": "wf-test-1"}},
    )
    assert out["state"].answer
