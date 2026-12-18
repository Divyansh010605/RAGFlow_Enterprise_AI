"""Prometheus observability metrics for RAGFlow Enterprise AI."""
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

REGISTRY = CollectorRegistry()

AGENT_REQUESTS_TOTAL = Counter(
    "agent_requests_total",
    "Total number of agent runs executed.",
    ["agent_id"],
    registry=REGISTRY,
)

AGENT_REQUEST_LATENCY_SECONDS = Histogram(
    "agent_request_latency_seconds",
    "Latency of agent invocations in seconds.",
    ["agent_id"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    registry=REGISTRY,
)

CACHE_HITS_TOTAL = Counter(
    "ragflow_cache_hits_total",
    "Total number of cache hits.",
    registry=REGISTRY,
)

CACHE_MISSES_TOTAL = Counter(
    "ragflow_cache_misses_total",
    "Total number of cache misses.",
    registry=REGISTRY,
)

LLM_FALLBACKS_TOTAL = Counter(
    "ragflow_llm_fallbacks_total",
    "Total number of times LLM calls fell back to offline/deterministic mode.",
    registry=REGISTRY,
)

DOCUMENTS_TOTAL = Gauge(
    "ragflow_documents_total",
    "Total documents indexed in workspace.",
    registry=REGISTRY,
)


def render_metrics(doc_count: int) -> tuple[str, str]:
    DOCUMENTS_TOTAL.set(doc_count)
    return generate_latest(REGISTRY).decode("utf-8"), CONTENT_TYPE_LATEST
