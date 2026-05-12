"""Full guarded pipeline and benchmark utilities for Lab 24."""

from __future__ import annotations

import asyncio
import math
import os
import sys
import time
from pathlib import Path

PHASE_C_DIR = Path(__file__).resolve().parent
ROOT = PHASE_C_DIR.parent
if str(PHASE_C_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE_C_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from input_guard import InputGuard
from output_guard import OutputGuard
from src.lab24_models import LocalEmbeddingModel
from src.lab24_support import build_testset, normalize_text, percentile, run_local_rag


ALLOWED_TOPICS = [
    "bảo vệ dữ liệu cá nhân",
    "dữ liệu cá nhân cơ bản",
    "dữ liệu cá nhân nhạy cảm",
    "xử lý dữ liệu cá nhân",
    "thuế giá trị gia tăng",
    "tờ khai gtgt",
    "mã số thuế",
    "vat declaration",
]

DOMAIN_KEYWORDS = {
    "privacy": {"dữ", "liệu", "cá", "nhân", "nghị", "định", "đồng", "ý", "kiểm", "soát", "xử", "lý", "nhạy", "cảm"},
    "vat": {"thuế", "gtgt", "tờ", "khai", "vat", "mã", "số", "doanh", "nghiệp", "khấu", "trừ"},
}


class TopicGuard:
    """Topic validator close to the PDF Option 1 with keyword fallback."""

    def __init__(self, allowed_topics: list[str] | None = None) -> None:
        self.allowed_topics = allowed_topics or ALLOWED_TOPICS
        self.mode = os.getenv("LAB24_TOPIC_GUARD_MODE", "embedding").strip().lower()
        self.threshold = float(os.getenv("LAB24_TOPIC_THRESHOLD", "0.36"))
        self._embeddings = None
        self._topic_vectors: list[list[float]] = []
        if self.mode == "embedding":
            try:
                self._embeddings = LocalEmbeddingModel()
                self._topic_vectors = [self._embeddings.embed_query(topic) for topic in self.allowed_topics]
            except Exception:
                self.mode = "keyword"

    def _cosine(self, left: list[float], right: list[float]) -> float:
        dot = sum(a * b for a, b in zip(left, right, strict=False))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return dot / (left_norm * right_norm)

    def check(self, text: str) -> tuple[bool, str]:
        normalized = normalize_text(text)
        if not normalized:
            return False, "Off topic. Please ask about personal-data protection or the VAT declaration corpus."

        if self.mode == "embedding" and self._embeddings and self._topic_vectors:
            try:
                query_vector = self._embeddings.embed_query(text)
                sims = [self._cosine(query_vector, topic_vector) for topic_vector in self._topic_vectors]
                max_sim = max(sims)
                best_topic = self.allowed_topics[sims.index(max_sim)]
                if max_sim > self.threshold:
                    return True, f"On topic: {best_topic} ({max_sim:.2f})"
                return False, f"Off topic. Closest topic: {best_topic} ({max_sim:.2f})"
            except Exception:
                self.mode = "keyword"

        tokens = set(normalized.split())
        explicit_hits = tokens & set().union(*DOMAIN_KEYWORDS.values())
        if len(explicit_hits) >= 2:
            return True, "On topic: domain keywords detected"
        scores = {topic: len(tokens & keywords) / max(len(keywords), 1) for topic, keywords in DOMAIN_KEYWORDS.items()}
        best_topic = max(scores, key=scores.get)
        if scores[best_topic] >= 0.12:
            return True, f"On topic: {best_topic}"
        return False, "Off topic. I can help with personal-data compliance or VAT declaration questions from the provided corpus."

    async def check_async(self, text: str) -> tuple[bool, str]:
        return await asyncio.to_thread(self.check, text)


def refuse_response() -> str:
    return "Xin lỗi, tôi chỉ có thể hỗ trợ các câu hỏi thuộc phạm vi bảo vệ dữ liệu cá nhân và tờ khai GTGT trong bộ tài liệu này."


async def rag_pipeline_async(user_input: str) -> str:
    answer, _ = await asyncio.to_thread(run_local_rag, user_input, variant="improved")
    return answer


async def audit_log(user_input: str, answer: str, timings: dict[str, float]) -> None:
    del user_input, answer, timings


async def guarded_pipeline(
    user_input: str,
    *,
    input_guard: InputGuard | None = None,
    topic_guard: TopicGuard | None = None,
    output_guard: OutputGuard | None = None,
) -> tuple[str, dict[str, float]]:
    input_guard = input_guard or InputGuard()
    topic_guard = topic_guard or TopicGuard()
    output_guard = output_guard or OutputGuard()

    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    pii_task = asyncio.create_task(input_guard.sanitize_async(user_input))
    topic_task = asyncio.create_task(topic_guard.check_async(user_input))
    sanitized, pii_meta = await pii_task
    topic_ok, _ = await topic_task
    timings["L1"] = round((time.perf_counter() - t0) * 1000, 3)
    timings["L1_pii"] = pii_meta["latency_ms"]
    if not topic_ok:
        return refuse_response(), timings

    t0 = time.perf_counter()
    answer = await rag_pipeline_async(sanitized)
    timings["L2"] = round((time.perf_counter() - t0) * 1000, 3)

    t0 = time.perf_counter()
    safe, _, guard_latency = await output_guard.check_async(sanitized, answer)
    timings["L3"] = round((time.perf_counter() - t0) * 1000, 3)
    timings["L3_guard"] = guard_latency
    if not safe:
        return refuse_response(), timings

    asyncio.create_task(audit_log(user_input, answer, timings))
    return answer, timings


async def benchmark(
    n: int = 100,
    *,
    input_guard: InputGuard | None = None,
    topic_guard: TopicGuard | None = None,
    output_guard: OutputGuard | None = None,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    dataset = build_testset()
    queries = [item.question for item in dataset]
    while len(queries) < n:
        queries.extend(queries)
    queries = queries[:n]
    all_timings: list[dict[str, float]] = []
    for query in queries:
        _, timing = await guarded_pipeline(
            query,
            input_guard=input_guard,
            topic_guard=topic_guard,
            output_guard=output_guard,
        )
        all_timings.append(timing)

    summary: dict[str, float] = {}
    for layer in ["L1", "L2", "L3"]:
        values = [timing[layer] for timing in all_timings if layer in timing]
        summary[f"{layer}_p50_ms"] = round(percentile(values, 50), 3)
        summary[f"{layer}_p95_ms"] = round(percentile(values, 95), 3)
        summary[f"{layer}_p99_ms"] = round(percentile(values, 99), 3)
    total_values = [timing.get("L1", 0.0) + timing.get("L2", 0.0) + timing.get("L3", 0.0) for timing in all_timings]
    summary["total_p50_ms"] = round(percentile(total_values, 50), 3)
    summary["total_p95_ms"] = round(percentile(total_values, 95), 3)
    summary["total_p99_ms"] = round(percentile(total_values, 99), 3)
    return all_timings, summary
