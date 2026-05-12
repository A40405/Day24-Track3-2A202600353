"""Production RAG pipeline: chunking, enrichment, hybrid search, rerank, eval."""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config import COHERE_API_KEY, RERANK_TOP_K, USE_COHERE_RERANK
from src.llm_client import chat_completion
from src.ingest import ingest_data
from src.m1_chunking import chunk_hierarchical, chunk_structure_aware, load_documents
from src.m2_search import HybridSearch
from src.m3_rerank import CohereReranker, CrossEncoderReranker
from src.m4_eval import evaluate_ragas, failure_analysis, load_test_set, save_report, write_failure_markdown
from src.m5_enrichment import enrich_chunks

LAST_LATENCY: dict[str, float] = {}


def build_pipeline():
    """Build and index the production RAG pipeline."""
    print("=" * 60)
    print("PRODUCTION RAG PIPELINE")
    print("=" * 60)
    latency: dict[str, float] = {}

    start = time.perf_counter()
    ingest_data()
    docs = load_documents()
    all_chunks = []
    for doc in docs:
        chunks = chunk_structure_aware(doc["text"], metadata=doc["metadata"])
        if not chunks:
            _, chunks = chunk_hierarchical(doc["text"], metadata=doc["metadata"])
        for index, chunk in enumerate(chunks):
            all_chunks.append(
                {
                    "text": chunk.text,
                    "metadata": {
                        **chunk.metadata,
                        "source": doc["metadata"].get("source", ""),
                        "chunk_id": f"{doc['metadata'].get('source', 'doc')}_{index}",
                    },
                }
            )
    latency["chunking_time"] = time.perf_counter() - start
    print(f"  {len(all_chunks)} chunks from {len(docs)} documents")

    start = time.perf_counter()
    enriched = enrich_chunks(all_chunks, methods=["contextual"])
    if enriched:
        all_chunks = [{"text": item.enriched_text, "metadata": item.auto_metadata} for item in enriched]
        print(f"  Enriched {len(enriched)} chunks")
    latency["enrichment_time"] = time.perf_counter() - start

    start = time.perf_counter()
    search = HybridSearch()
    search.index(all_chunks)
    latency["indexing_time"] = time.perf_counter() - start

    reranker = CohereReranker() if USE_COHERE_RERANK and COHERE_API_KEY else CrossEncoderReranker()
    LAST_LATENCY.clear()
    LAST_LATENCY.update(latency)
    return search, reranker


def run_query(query: str, search: HybridSearch, reranker: CrossEncoderReranker) -> tuple[str, list[str], dict[str, float]]:
    """Run one query through retrieval, reranking, and answer generation."""
    latency: dict[str, float] = {}
    start = time.perf_counter()
    results = search.search(query)
    latency["retrieval_time"] = time.perf_counter() - start

    docs = [{"text": r.text, "score": r.score, "metadata": r.metadata} for r in results]
    start = time.perf_counter()
    reranked = reranker.rerank(query, docs, top_k=RERANK_TOP_K)
    latency["rerank_time"] = time.perf_counter() - start
    contexts = [r.text for r in reranked] if reranked else [r.text for r in results[:3]]

    start = time.perf_counter()
    answer = _generate_answer(query, contexts)
    latency["generation_time"] = time.perf_counter() - start
    return answer, contexts, latency


def evaluate_pipeline(search: HybridSearch, reranker: CrossEncoderReranker):
    """Run test-set evaluation and save JSON/markdown reports."""
    print("\n[Eval] Running queries...")
    test_set = load_test_set()
    questions, answers, all_contexts, ground_truths = [], [], [], []
    latency_totals = dict(LAST_LATENCY)

    for index, item in enumerate(test_set):
        answer, contexts, query_latency = run_query(item["question"], search, reranker)
        for key, value in query_latency.items():
            latency_totals[key] = latency_totals.get(key, 0.0) + value
        questions.append(item["question"])
        answers.append(answer)
        all_contexts.append(contexts)
        ground_truths.append(item["ground_truth"])
        print(f"  [{index + 1}/{len(test_set)}] {item['question'][:50]}...")

    start = time.perf_counter()
    results = evaluate_ragas(questions, answers, all_contexts, ground_truths)
    latency_totals["eval_time"] = time.perf_counter() - start
    results["latency_breakdown"] = latency_totals

    print("\n" + "=" * 60)
    print("PRODUCTION RAG SCORES")
    print("=" * 60)
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        score = results.get(metric, 0.0)
        print(f"  {'OK' if score >= 0.75 else '--'} {metric}: {score:.4f}")

    failures = failure_analysis(results.get("per_question", []), bottom_n=5)
    save_report(results, failures, path="ragas_report.json")
    write_failure_markdown(results, failures)
    return results


def _generate_answer(query: str, contexts: list[str]) -> str:
    if not contexts:
        raise ValueError("No retrieved contexts available for generation.")
    context_text = "\n\n".join(contexts)
    llm_answer = chat_completion(
        "Chi tra loi dua tren context duoc cung cap. Neu khong co thong tin, noi khong tim thay trong tai lieu.",
        f"Context:\n{context_text}\n\nCau hoi: {query}",
        max_tokens=300,
        temperature=0,
    )
    if llm_answer:
        return llm_answer
    raise RuntimeError("Real LLM generation failed. Check GITHUB_TOKEN/OPENAI_API_KEY and model access.")


if __name__ == "__main__":
    start_time = time.time()
    built_search, built_reranker = build_pipeline()
    evaluate_pipeline(built_search, built_reranker)
    print(f"\nTotal: {time.time() - start_time:.1f}s")
