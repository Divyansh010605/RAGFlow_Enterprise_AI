from app.agents import AgentState, analyze
from app.query_transform import select_strategy, transform_query


def test_strategy_selection():
    assert select_strategy("What is the manager for that?", history=[{"role": "user", "content": "South region"}]) == "rewrite"
    assert select_strategy("What is the retention policy and how are tokens revoked?") == "multi_query"
    assert select_strategy("How does RRF fusion work?") == "hyde"
    assert select_strategy("List all documents") == "none"


def test_query_transform_caching_and_offline_fallbacks():
    history = [{"role": "user", "content": "Tell me about Q3 South region revenue."}]
    first = transform_query("Who manages it?", history=history, enabled=True)
    assert first["strategy"] == "rewrite"
    assert first["cached"] is False
    assert "South" in first["queries"][0] or "revenue" in first["queries"][0]

    second = transform_query("Who manages it?", history=history, enabled=True)
    assert second["cached"] is True
    assert second["queries"] == first["queries"]


def test_query_analyzer_populates_transformed_queries():
    st = analyze(AgentState(query="How does caching work and what happens when Redis is down?", user_id="u1"))
    assert st.query_strategy in {"multi_query", "hyde", "rewrite", "none"}
    assert len(st.transformed_queries) >= 1
