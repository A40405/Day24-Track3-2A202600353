"""Module 5: real LLM-based chunk enrichment."""

import json
import os
import re
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GITHUB_TOKEN, OPENAI_API_KEY, USE_GITHUB_MODELS, USE_LLM_ENRICHMENT
from src.llm_client import chat_completion


@dataclass
class EnrichedChunk:
    """A chunk enriched before embedding/indexing."""

    original_text: str
    enriched_text: str
    summary: str
    hypothesis_questions: list[str]
    auto_metadata: dict
    method: str


def summarize_chunk(text: str) -> str:
    """Create a real LLM summary for a chunk."""
    return _llm_text(
        "Tom tat doan van sau trong 2 cau ngan gon bang tieng Viet.",
        text,
        max_tokens=150,
    )


def generate_hypothesis_questions(text: str, n_questions: int = 3) -> list[str]:
    """Generate likely questions answered by a chunk using a real LLM."""
    raw = _llm_text(
        f"Tao {n_questions} cau hoi ma doan van co the tra loi. Moi cau tren mot dong.",
        text,
        max_tokens=200,
    )
    questions = [_clean_question(line) for line in raw.splitlines()]
    return [q for q in questions if q][:n_questions]


def contextual_prepend(text: str, document_title: str = "") -> str:
    """Prepend an LLM-written context sentence while preserving original text."""
    context = _llm_text(
        "Viet 1 cau ngan mo ta doan van nam o dau trong tai lieu va noi ve chu de gi.",
        f"Tai lieu: {document_title}\n\nDoan van:\n{text}",
        max_tokens=80,
    )
    return f"{context}\n\n{text}"


def extract_metadata(text: str) -> dict:
    """Extract metadata with a real LLM and require valid JSON."""
    raw = _llm_text(
        (
            "Tra ve DUY NHAT mot JSON object hop le, khong markdown, khong giai thich. "
            'Schema: {"topic": "...", "entities": ["..."], "category": "policy|hr|it|finance", "language": "vi"}'
        ),
        text,
        max_tokens=500,
    )
    return _parse_json_object(raw)


def enrich_chunks(chunks: list[dict], methods: list[str] | None = None) -> list[EnrichedChunk]:
    """Run selected real LLM enrichment methods on chunks."""
    methods = methods or ["contextual", "hyqa", "metadata"]
    method_set = set(methods)
    use_full = "full" in method_set
    enriched: list[EnrichedChunk] = []

    for chunk in chunks:
        text = chunk.get("text", "")
        metadata = chunk.get("metadata", {})
        summary = summarize_chunk(text) if use_full or "summary" in method_set else ""
        questions = generate_hypothesis_questions(text) if use_full or "hyqa" in method_set else []
        enriched_text = contextual_prepend(text, metadata.get("source", "")) if use_full or "contextual" in method_set else text
        auto_meta = extract_metadata(text) if use_full or "metadata" in method_set else {}
        if questions:
            enriched_text = f"{enriched_text}\n\nCau hoi gia dinh: " + " ".join(questions)
        enriched.append(
            EnrichedChunk(
                original_text=text,
                enriched_text=enriched_text,
                summary=summary,
                hypothesis_questions=questions,
                auto_metadata={**metadata, **auto_meta},
                method="+".join(methods),
            )
        )
    return enriched


def _llm_text(system: str, user: str, max_tokens: int) -> str:
    if not USE_LLM_ENRICHMENT:
        raise RuntimeError("Real LLM enrichment is disabled. Set USE_LLM_ENRICHMENT=1.")
    if not ((USE_GITHUB_MODELS and GITHUB_TOKEN) or OPENAI_API_KEY):
        raise RuntimeError("Real LLM enrichment requires GITHUB_TOKEN/GITHUB_API_KEY or OPENAI_API_KEY.")
    return chat_completion(system, user, max_tokens=max_tokens, temperature=0, raise_on_error=True) or ""


def _clean_question(line: str) -> str:
    question = line.strip().lstrip("0123456789.-) ")
    return question if question.endswith("?") else f"{question}?"


def _parse_json_object(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"LLM metadata response did not contain a JSON object: {raw[:300]}")
    candidate = cleaned[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid LLM metadata JSON: {candidate[:500]}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"LLM metadata response must be a JSON object, got {type(parsed).__name__}")
    return parsed


if __name__ == "__main__":
    sample = "Nhan vien chinh thuc duoc nghi phep nam 12 ngay lam viec moi nam."
    print(summarize_chunk(sample))
    print(generate_hypothesis_questions(sample))
    print(contextual_prepend(sample, "So tay nhan vien"))
    print(extract_metadata(sample))
