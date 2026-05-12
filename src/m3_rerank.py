"""Module 3: Real reranking with BAAI/bge-reranker-v2-m3."""

import os
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import COHERE_API_KEY, COHERE_RERANK_MODEL, RERANK_TOP_K


@dataclass
class RerankResult:
    text: str
    original_score: float
    rerank_score: float
    metadata: dict
    rank: int


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        self.model_name = model_name
        self._model = None
        self._model_kind = ""

    def _load_model(self):
        """Lazy-load a real reranker. Missing dependencies are hard errors."""
        if self._model is not None:
            return self._model
        try:
            from FlagEmbedding import FlagReranker

            self._model = FlagReranker(self.model_name, use_fp16=False)
            self._model_kind = "flag"
        except ImportError:
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name)
                self._model_kind = "cross_encoder"
            except ImportError as exc:
                raise ImportError(
                    "Real reranking requires FlagEmbedding or sentence-transformers. "
                    "Install dependencies from requirements.txt."
                ) from exc
        return self._model

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        """Rerank documents and return the best top_k results."""
        if not documents:
            return []
        model = self._load_model()
        scores: list[float]
        if model and self._model_kind == "flag":
            pairs = [(query, doc.get("text", "")) for doc in documents]
            raw_scores = model.compute_score(pairs)
            scores = [float(score) for score in _as_list(raw_scores)]
        elif model and self._model_kind == "cross_encoder":
            pairs = [(query, doc.get("text", "")) for doc in documents]
            raw_scores = model.predict(pairs)
            scores = [float(score) for score in _as_list(raw_scores)]
        else:
            raise RuntimeError("Reranker model did not load correctly.")

        combined = sorted(zip(scores, documents, strict=False), key=lambda item: item[0], reverse=True)
        return [
            RerankResult(
                text=doc.get("text", ""),
                original_score=float(doc.get("score", 0.0)),
                rerank_score=float(score),
                metadata=doc.get("metadata", {}),
                rank=index + 1,
            )
            for index, (score, doc) in enumerate(combined[:top_k])
        ]


class CohereReranker:
    """Real Cohere multilingual reranker using the v2 rerank API."""

    def __init__(self, model_name: str = COHERE_RERANK_MODEL) -> None:
        if not COHERE_API_KEY:
            raise RuntimeError("COHERE_API_KEY is required for Cohere reranking.")
        self.model_name = model_name
        self._client = None

    def _load_client(self):
        if self._client is None:
            import cohere

            try:
                self._client = cohere.ClientV2(COHERE_API_KEY)
            except TypeError:
                self._client = cohere.Client(COHERE_API_KEY)
        return self._client

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        if not documents:
            return []
        client = self._load_client()
        texts = [doc.get("text", "") for doc in documents]
        response = client.rerank(model=self.model_name, query=query, documents=texts, top_n=min(top_k, len(texts)))
        results = []
        for rank, item in enumerate(response.results, start=1):
            index = int(item.index)
            doc = documents[index]
            results.append(
                RerankResult(
                    text=doc.get("text", ""),
                    original_score=float(doc.get("score", 0.0)),
                    rerank_score=float(item.relevance_score),
                    metadata=doc.get("metadata", {}),
                    rank=rank,
                )
            )
        return results


class FlashrankReranker:
    """Flashrank reranker wrapper."""

    def __init__(self) -> None:
        self._model = None

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        from flashrank import Ranker, RerankRequest

        if self._model is None:
            self._model = Ranker()
        passages = [
            {"id": index, "text": doc.get("text", ""), "metadata": doc.get("metadata", {}), "score": doc.get("score", 0.0)}
            for index, doc in enumerate(documents)
        ]
        ranked = self._model.rerank(RerankRequest(query=query, passages=passages))[:top_k]
        return [
            RerankResult(
                text=item.get("text", ""),
                original_score=float(item.get("score", 0.0)),
                rerank_score=float(item.get("score", 0.0)),
                metadata=item.get("metadata", {}),
                rank=index + 1,
            )
            for index, item in enumerate(ranked)
        ]


def benchmark_reranker(reranker, query: str, documents: list[dict], n_runs: int = 5) -> dict:
    """Benchmark reranker latency in milliseconds."""
    times = []
    for _ in range(max(n_runs, 1)):
        start = time.perf_counter()
        reranker.rerank(query, documents)
        times.append((time.perf_counter() - start) * 1000)
    return {"avg_ms": sum(times) / len(times), "min_ms": min(times), "max_ms": max(times), "n_runs": len(times)}


def _as_list(value) -> list:
    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        return list(value)
    except TypeError:
        return [value]


if __name__ == "__main__":
    query = "Nhan vien duoc nghi phep bao nhieu ngay?"
    docs = [
        {"text": "Nhan vien duoc nghi 12 ngay/nam.", "score": 0.8, "metadata": {}},
        {"text": "Mat khau thay doi moi 90 ngay.", "score": 0.7, "metadata": {}},
    ]
    for result in CrossEncoderReranker().rerank(query, docs):
        print(f"[{result.rank}] {result.rerank_score:.4f} | {result.text}")
