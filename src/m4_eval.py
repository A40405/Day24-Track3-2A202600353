"""Module 4: Real RAGAS evaluation plus failure analysis."""

import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    EMBEDDING_MODEL,
    GITHUB_MODELS_BASE_URL,
    GITHUB_MODELS_MODEL,
    GITHUB_TOKEN,
    OPENAI_API_KEY,
    TEST_SET_PATH,
    USE_REAL_RAGAS,
)

METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


@dataclass
class EvalResult:
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float


def load_test_set(path: str = TEST_SET_PATH) -> list[dict]:
    """Load test set and normalize common answer field names."""
    with open(path, encoding="utf-8") as f:
        content = f.read()
    try:
        raw = json.loads(content)
    except json.JSONDecodeError:
        raw = json.loads(re.sub(r",\s*([\]}])", r"\1", content))
    if isinstance(raw, dict):
        raw = raw.get("data") or raw.get("questions") or raw.get("items") or []
    items = []
    for row in raw:
        question = row.get("question", "")
        ground_truth = row.get("ground_truth") or row.get("answer") or row.get("reference") or ""
        items.append({"question": question, "ground_truth": ground_truth, "contexts": row.get("contexts", [])})
    return items


def evaluate_ragas(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str],
) -> dict:
    """Run real RAGAS evaluation."""
    if not USE_REAL_RAGAS:
        raise RuntimeError("Real RAGAS is disabled. Set USE_REAL_RAGAS=1.")
    if not (OPENAI_API_KEY or GITHUB_TOKEN):
        raise RuntimeError("Real RAGAS requires OPENAI_API_KEY or GITHUB_TOKEN/GITHUB_API_KEY.")
    return _evaluate_with_ragas(questions, answers, contexts, ground_truths)


def failure_analysis(eval_results: list[EvalResult], bottom_n: int = 10) -> list[dict]:
    """Analyze bottom-N worst questions using a diagnostic tree."""
    enriched = []
    for result in eval_results:
        scores = {metric: float(getattr(result, metric)) for metric in METRICS}
        avg_score = sum(scores.values()) / len(scores)
        worst_metric = min(scores, key=scores.get)
        diagnosis, suggested_fix, error_tree_path = _diagnose(worst_metric, scores[worst_metric])
        enriched.append(
            {
                "question": result.question,
                "answer": result.answer,
                "ground_truth": result.ground_truth,
                "contexts": result.contexts,
                "scores": scores,
                "avg_score": avg_score,
                "worst_metric": worst_metric,
                "score": scores[worst_metric],
                "diagnosis": diagnosis,
                "suggested_fix": suggested_fix,
                "error_tree_path": error_tree_path,
            }
        )
    return sorted(enriched, key=lambda item: item["avg_score"])[:bottom_n]


def save_report(results: dict, failures: list[dict], path: str = "ragas_report.json") -> None:
    """Save JSON report in a format accepted by tests and check_lab.py."""
    report_path = path if os.path.dirname(path) else os.path.join("reports", path)
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    per_question = [_serialize_eval(item) for item in results.get("per_question", [])]
    aggregate = {metric: _float(results.get(metric, 0.0)) for metric in METRICS}
    report = {
        "aggregate": aggregate,
        "overall_scores": aggregate,
        "num_questions": len(per_question),
        "evaluation_mode": results.get("evaluation_mode", "ragas"),
        "latency_breakdown": results.get("latency_breakdown", {}),
        "per_question": per_question,
        "failures": failures,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Report saved to {report_path}")


def write_failure_markdown(results: dict, failures: list[dict], path: str = "analysis/failure_analysis.md") -> None:
    """Write the group failure analysis markdown deliverable."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    aggregate = {metric: _float(results.get(metric, 0.0)) for metric in METRICS}
    lines = [
        "# Failure Analysis - Lab 18 Production RAG",
        "",
        "## Overall RAGAS scores",
        "",
        "| Metric | Score |",
        "|---|---:|",
    ]
    lines.extend(f"| {metric} | {score:.4f} |" for metric, score in aggregate.items())
    lines.extend(
        [
            "",
            "## Bottom-5 failed questions",
            "",
        ]
    )
    for index, failure in enumerate(failures[:5], start=1):
        context_preview = " ".join(failure.get("contexts", [])[:2])[:500]
        score_text = ", ".join(f"{k}={v:.3f}" for k, v in failure.get("scores", {}).items())
        lines.extend(
            [
                f"### Case {index}",
                "",
                f"- Question: {failure.get('question', '')}",
                f"- Expected/Ground truth: {failure.get('ground_truth', '')}",
                f"- Actual answer: {failure.get('answer', '')}",
                f"- Retrieved contexts summary: {context_preview}",
                f"- Scores: {score_text}",
                f"- Worst metric: {failure.get('worst_metric', '')}",
                f"- Diagnosis: {failure.get('diagnosis', '')}",
                f"- Suggested fix: {failure.get('suggested_fix', '')}",
                "",
                "Error Tree walkthrough:",
                "",
                "```text",
                "Question failed?",
                "|- Output grounded in context?",
                "|  |- No -> Generation failure / faithfulness issue",
                "|  `- Yes",
                "|- Retrieved context contains answer?",
                "|  |- No -> Retrieval or chunking failure",
                "|  `- Yes",
                "`- Top context too noisy?",
                "   |- Yes -> Reranking / context precision issue",
                "   `- No -> Prompt / answer relevancy issue",
                "```",
                "",
            ]
        )
    lines.extend(
        [
            "## Common Failure Patterns",
            "",
            "- Retrieval recall drops when the corpus lacks explicit answer-bearing chunks.",
            "- Context precision drops when dense retrieval retrieves semantically broad but noisy passages.",
            "- Generation quality depends on whether the LLM follows the provided-context-only prompt.",
            "",
            "## Prioritized Fixes",
            "",
            "1. Add a larger Vietnamese test set with representative questions.",
            "2. Tune chunk size and hybrid top_k for legal/finance PDF-derived text.",
            "3. Enable real RAGAS and LLM generation when API keys are available.",
            "4. Add reranker thresholding to remove noisy contexts before generation.",
            "",
        ]
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _evaluate_with_ragas(questions: list[str], answers: list[str], contexts: list[list[str]], ground_truths: list[str]) -> dict:
    if GITHUB_TOKEN and not OPENAI_API_KEY:
        os.environ["OPENAI_API_KEY"] = GITHUB_TOKEN
        os.environ["OPENAI_BASE_URL"] = GITHUB_MODELS_BASE_URL
        os.environ["OPENAI_API_BASE"] = GITHUB_MODELS_BASE_URL
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
    from ragas.run_config import RunConfig

    dataset = Dataset.from_dict(
        {"question": questions, "answer": answers, "contexts": contexts, "ground_truth": ground_truths}
    )
    llm = _build_ragas_llm()
    embeddings = _SentenceTransformerEmbeddings()
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(timeout=300, max_retries=3, max_wait=30, max_workers=2),
        raise_exceptions=False,
        batch_size=2,
    )
    df = result.to_pandas()
    per_question = []
    for index, row in df.iterrows():
        per_question.append(
            EvalResult(
                question=str(_row_get(row, "question", questions[index] if index < len(questions) else "")),
                answer=str(_row_get(row, "answer", answers[index] if index < len(answers) else "")),
                contexts=list(_row_get(row, "contexts", contexts[index] if index < len(contexts) else [])),
                ground_truth=str(_row_get(row, "ground_truth", ground_truths[index] if index < len(ground_truths) else "")),
                faithfulness=_float(row.get("faithfulness", 0.0)),
                answer_relevancy=_float(row.get("answer_relevancy", 0.0)),
                context_precision=_float(row.get("context_precision", 0.0)),
                context_recall=_float(row.get("context_recall", 0.0)),
            )
        )
    output = {metric: sum(getattr(item, metric) for item in per_question) / max(len(per_question), 1) for metric in METRICS}
    output["per_question"] = per_question
    output["evaluation_mode"] = "ragas"
    return output


def _row_get(row, key: str, fallback):
    try:
        value = row.get(key, fallback)
    except AttributeError:
        value = fallback
    if value is None:
        return fallback
    if isinstance(value, float) and math.isnan(value):
        return fallback
    if isinstance(value, str) and value == "":
        return fallback
    return value


def _build_ragas_llm():
    from langchain_openai import ChatOpenAI

    if GITHUB_TOKEN and not OPENAI_API_KEY:
        return ChatOpenAI(
            api_key=GITHUB_TOKEN,
            base_url=GITHUB_MODELS_BASE_URL,
            model=GITHUB_MODELS_MODEL,
            temperature=0,
            max_tokens=4096,
        )
    return ChatOpenAI(model="gpt-4o-mini", temperature=0, max_tokens=4096)


class _SentenceTransformerEmbeddings:
    """LangChain-compatible embeddings backed by the real BGE-M3 model."""

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, batch_size=2, normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, vector)) for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(text, normalize_embeddings=True, show_progress_bar=False)
        return list(map(float, vector))


def _diagnose(metric: str, score: float) -> tuple[str, str, str]:
    del score
    mapping = {
        "faithfulness": (
            "LLM hallucinating - generating info not in context",
            "Tighten prompt: only use provided context and cite retrieved evidence",
            "Generation failure",
        ),
        "context_recall": (
            "Missing relevant chunks in retrieval",
            "Improve chunking strategy, increase top_k, or add query rewriting",
            "PreRAG/Retrieval failure",
        ),
        "context_precision": (
            "Too many irrelevant chunks retrieved",
            "Add/tune reranking, adjust hybrid search weights, or filter noisy chunks",
            "Retrieval/Reranking failure",
        ),
        "answer_relevancy": (
            "Answer does not match question intent",
            "Improve generation prompt or add query rewrite",
            "Generation/Query understanding failure",
        ),
    }
    return mapping.get(metric, mapping["answer_relevancy"])


def _serialize_eval(item: EvalResult | dict) -> dict:
    if isinstance(item, EvalResult):
        data = asdict(item)
    else:
        data = dict(item)
    scores = {metric: _float(data.get(metric, 0.0)) for metric in METRICS}
    data["scores"] = scores
    data["avg_score"] = sum(scores.values()) / len(scores)
    return data


def _float(value) -> float:
    try:
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return 0.0
        return number
    except Exception:
        return 0.0


if __name__ == "__main__":
    test_set = load_test_set()
    print(f"Loaded {len(test_set)} test questions")
