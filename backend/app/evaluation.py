import json
import re
from .agents import fallback_synthesize
from .enterprise import answer_with_llm, generate_text_with_llm
from .rag import search, tokens


def _compute_context_relevance(question: str, results: list[dict]) -> float:
    if not results:
        return 0.0
    q_terms = set(tokens(question))
    context_terms = set()
    for item in results:
        context_terms.update(tokens(item.get("text", "")))
    term_coverage = len(q_terms & context_terms) / len(q_terms) if q_terms else 0.0
    raw_score = sum(float(item.get("score", 0.0)) for item in results) / (len(results) * 3 or 1)
    # Blend retrieval score and lexical coverage so both RRF (small floats) and BM25 scores calibrate well
    blended = max(min(1.0, raw_score), term_coverage * 0.9)
    return round(min(1.0, blended), 2)


def _offline_faithfulness(answer: str, results: list[dict]) -> float:
    if not results or not answer.strip():
        return 0.0
    context_tokens = set()
    for item in results:
        context_tokens.update(tokens(item.get("text", "")))
    if not context_tokens:
        return 0.0

    # Split answer into sentences, skipping pure markdown headers
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", answer)
        if s.strip() and not s.strip().startswith("#") and not s.strip().startswith("**Source:")
    ]
    if not sentences:
        return 0.0

    ratios: list[float] = []
    for sent in sentences:
        s_tokens = [t for t in tokens(sent) if len(t) > 2]
        if not s_tokens:
            continue
        supported = sum(1 for t in s_tokens if t in context_tokens)
        ratios.append(supported / len(s_tokens))
    if not ratios:
        return 0.0
    return round(min(1.0, sum(ratios) / len(ratios)), 2)


def _llm_faithfulness(answer: str, results: list[dict]) -> float | None:
    if not results or not answer.strip():
        return None
    context = "\n\n".join(item.get("text", "")[:1000] for item in results[:5])
    prompt = (
        f"Context:\n{context}\n\n"
        f"Answer:\n{answer}\n\n"
        "Evaluate faithfulness: what fraction (0.0 to 1.0) of factual claims in the Answer are directly supported by the Context? "
        'Respond ONLY with JSON: {"faithfulness": <float>}'
    )
    raw = generate_text_with_llm(
        prompt,
        "You are a strict RAG faithfulness evaluator. Return only valid JSON.",
        temperature=0.0,
    )
    if not raw:
        return None
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        val = float(json.loads(match.group(0)).get("faithfulness", -1))
        if 0.0 <= val <= 1.0:
            return round(val, 2)
    except Exception:
        pass
    return None


def evaluate_retrieval(question: str, user_id: str, answer: str | None = None) -> dict:
    results = search(question, user_id, 5)
    context_relevance = _compute_context_relevance(question, results)

    generated_answer = answer
    if generated_answer is None:
        if results:
            generated_answer = answer_with_llm(question, results) or fallback_synthesize(question, results)
        else:
            generated_answer = ""

    faithfulness = _llm_faithfulness(generated_answer, results)
    if faithfulness is None:
        faithfulness = _offline_faithfulness(generated_answer, results)

    q_terms = set(tokens(question))
    a_terms = set(tokens(generated_answer))
    answer_relevance = (
        round(min(1.0, len(q_terms & a_terms) / len(q_terms)), 2)
        if q_terms and a_terms
        else context_relevance
    )

    return {
        "question": question,
        "retrieved": len(results),
        "context_relevance": context_relevance,
        "answer_relevance": answer_relevance,
        "faithfulness": faithfulness,
        "ragas_ready": True,
    }
