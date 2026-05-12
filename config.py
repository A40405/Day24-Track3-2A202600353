"""Shared configuration for Lab 18."""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
def _clean_secret(value: str) -> str:
    value = (value or "").strip().strip('"').strip("'")
    placeholders = ("your_", "điền", "dien", "sk-...", "...")
    if not value or not value.isascii() or value.lower().startswith(placeholders):
        return ""
    return value


OPENAI_API_KEY = _clean_secret(os.getenv("OPENAI_API_KEY", ""))
COHERE_API_KEY = _clean_secret(os.getenv("COHERE_API_KEY", ""))
COHERE_RERANK_MODEL = os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5")
USE_COHERE_RERANK = os.getenv("USE_COHERE_RERANK", "1").lower() in {"1", "true", "yes"}
GITHUB_TOKEN = (
    _clean_secret(os.getenv("GITHUB_TOKEN", ""))
    or _clean_secret(os.getenv("GITHUB_API_KEY", ""))
    or _clean_secret(os.getenv("GH_TOKEN", ""))
)
GITHUB_MODELS_BASE_URL = os.getenv("GITHUB_MODELS_BASE_URL", "https://models.inference.ai.azure.com/")
GITHUB_MODELS_MODEL = os.getenv("GITHUB_MODELS_MODEL", "gpt-4o-mini")
USE_GITHUB_MODELS = os.getenv("USE_GITHUB_MODELS", "").lower() in {"1", "true", "yes"}
USE_REAL_EMBEDDINGS = os.getenv("USE_REAL_EMBEDDINGS", "1").lower() in {"1", "true", "yes"}
USE_REAL_RERANKER = os.getenv("USE_REAL_RERANKER", "1").lower() in {"1", "true", "yes"}
USE_REAL_RAGAS = os.getenv("USE_REAL_RAGAS", "1").lower() in {"1", "true", "yes"}
USE_LLM_ENRICHMENT = os.getenv("USE_LLM_ENRICHMENT", "1").lower() in {"1", "true", "yes"}

# --- Qdrant ---
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "lab18_production"
NAIVE_COLLECTION = "lab18_naive"

# --- Embedding ---
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIM = 1024

# --- Chunking ---
HIERARCHICAL_PARENT_SIZE = 2048
HIERARCHICAL_CHILD_SIZE = 256
SEMANTIC_THRESHOLD = 0.85

# --- Search ---
BM25_TOP_K = 20
DENSE_TOP_K = 20
HYBRID_TOP_K = 20
RERANK_TOP_K = 3

# --- Paths ---
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TEST_SET_PATH = os.path.join(os.path.dirname(__file__), "test_set.json")
