"""Module 2: Hybrid search with Vietnamese BM25, BGE-M3 embeddings, Qdrant, and RRF."""

import os
import re
import socket
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BM25_TOP_K, COLLECTION_NAME, DENSE_TOP_K, EMBEDDING_MODEL, HYBRID_TOP_K, QDRANT_HOST, QDRANT_PORT


@dataclass
class SearchResult:
    text: str
    score: float
    metadata: dict
    method: str


def segment_vietnamese(text: str) -> str:
    """Segment Vietnamese text with underthesea."""
    from underthesea import word_tokenize

    return word_tokenize(text, format="text")


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", segment_vietnamese(text).lower(), flags=re.UNICODE)


class BM25Search:
    def __init__(self) -> None:
        self.corpus_tokens: list[list[str]] = []
        self.documents: list[dict] = []
        self.bm25 = None
        self.idf: dict[str, float] = {}
        self.avgdl = 0.0

    def index(self, chunks: list[dict]) -> None:
        """Build BM25 index from chunks."""
        self.documents = chunks
        self.corpus_tokens = [_tokens(chunk.get("text", "")) for chunk in chunks]
        from rank_bm25 import BM25Okapi

        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(self, query: str, top_k: int = BM25_TOP_K) -> list[SearchResult]:
        """Search using rank_bm25 or a deterministic BM25 fallback."""
        if not self.documents:
            return []
        query_tokens = _tokens(query)
        scores = [float(s) for s in self.bm25.get_scores(query_tokens)]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            SearchResult(
                text=self.documents[i].get("text", ""),
                score=scores[i],
                metadata=self.documents[i].get("metadata", {}),
                method="bm25",
            )
            for i in ranked
        ]


class DenseSearch:
    """Dense search using SentenceTransformer(BAAI/bge-m3) and Qdrant."""

    def __init__(self) -> None:
        self._encoder = None
        self.documents: list[dict] = []
        self.vectors: list[list[float]] = []
        self.client = None
        self.qdrant_collections: set[str] = set()

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(EMBEDDING_MODEL)
        return self._encoder

    def index(self, chunks: list[dict], collection: str = COLLECTION_NAME) -> None:
        """Encode chunks with BGE-M3 and index them in Qdrant."""
        self.documents = chunks
        texts = [chunk.get("text", "") for chunk in chunks]
        encoder = self._get_encoder()
        encoded = encoder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        self.vectors = [list(map(float, vector)) for vector in encoded]
        self._index_qdrant(collection)

    def search(self, query: str, top_k: int = DENSE_TOP_K, collection: str = COLLECTION_NAME) -> list[SearchResult]:
        """Search dense vectors in Qdrant."""
        if not self.documents:
            return []
        encoder = self._get_encoder()
        query_vector = list(map(float, encoder.encode(query, normalize_embeddings=True)))
        return self._search_qdrant(query_vector, top_k, collection)

    def _get_qdrant_client(self):
        if self.client is None:
            if not _port_open(QDRANT_HOST, QDRANT_PORT):
                raise ConnectionError(
                    f"Qdrant is not reachable at {QDRANT_HOST}:{QDRANT_PORT}. "
                    "Run: docker compose up -d"
                )
            from qdrant_client import QdrantClient

            client = QdrantClient(
                host=QDRANT_HOST,
                port=QDRANT_PORT,
                timeout=10,
                check_compatibility=False,
            )
            client.get_collections()
            self.client = client
        return self.client

    def _index_qdrant(self, collection: str) -> None:
        client = self._get_qdrant_client()
        if not self.vectors:
            raise ValueError("Cannot index an empty vector set into Qdrant.")
        from qdrant_client.models import Distance, PointStruct, VectorParams

        vector_size = len(self.vectors[0])
        try:
            client.recreate_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
        except AttributeError:
            try:
                client.delete_collection(collection_name=collection)
            except Exception:
                pass
            client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
        points = [
            PointStruct(
                id=index,
                vector=vector,
                payload={**self.documents[index].get("metadata", {}), "text": self.documents[index].get("text", "")},
            )
            for index, vector in enumerate(self.vectors)
        ]
        client.upsert(collection_name=collection, points=points)
        self.qdrant_collections.add(collection)

    def _search_qdrant(self, query_vector: list[float], top_k: int, collection: str) -> list[SearchResult]:
        if collection not in self.qdrant_collections:
            raise ValueError(f"Collection '{collection}' has not been indexed in this process.")
        client = self._get_qdrant_client()
        if hasattr(client, "search"):
            hits = client.search(collection_name=collection, query_vector=query_vector, limit=top_k)
        else:
            response = client.query_points(collection_name=collection, query=query_vector, limit=top_k)
            hits = response.points
        results = []
        for hit in hits:
            payload = getattr(hit, "payload", {}) or {}
            results.append(
                SearchResult(
                    text=payload.get("text", ""),
                    score=float(getattr(hit, "score", 0.0)),
                    metadata={k: v for k, v in payload.items() if k != "text"},
                    method="dense",
                )
            )
        return results


def reciprocal_rank_fusion(
    results_list: list[list[SearchResult]],
    k: int = 60,
    top_k: int = HYBRID_TOP_K,
) -> list[SearchResult]:
    """Merge ranked lists using reciprocal rank fusion."""
    fused: dict[str, dict] = {}
    for results in results_list:
        for rank, result in enumerate(results, start=1):
            key = result.metadata.get("chunk_id") or result.metadata.get("child_id") or result.text
            entry = fused.setdefault(key, {"score": 0.0, "result": result})
            entry["score"] += 1.0 / (k + rank)
    ranked = sorted(fused.values(), key=lambda item: item["score"], reverse=True)[:top_k]
    return [
        SearchResult(
            text=item["result"].text,
            score=float(item["score"]),
            metadata=item["result"].metadata,
            method="hybrid",
        )
        for item in ranked
    ]


class HybridSearch:
    """Combines BM25 and dense search."""

    def __init__(self) -> None:
        self.bm25 = BM25Search()
        self.dense = DenseSearch()

    def index(self, chunks: list[dict]) -> None:
        self.bm25.index(chunks)
        self.dense.index(chunks)

    def search(self, query: str, top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
        bm25_results = self.bm25.search(query, top_k=BM25_TOP_K)
        dense_results = self.dense.search(query, top_k=DENSE_TOP_K)
        return reciprocal_rank_fusion([bm25_results, dense_results], top_k=top_k)


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.25):
            return True
    except OSError:
        return False


if __name__ == "__main__":
    sample = "Nhan vien duoc nghi phep nam"
    print(f"Original:  {sample}")
    print(f"Segmented: {segment_vietnamese(sample)}")
