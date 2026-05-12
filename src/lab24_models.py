"""Small model helpers for Lab 24.

These wrappers prefer real backends when credentials are available in `.env`,
while still keeping small local fallbacks for modest hardware.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv


load_dotenv()


def _clean_secret(value: str) -> str:
    value = (value or "").strip().strip('"').strip("'")
    placeholders = ("your_", "điền", "dien", "sk-...", "...")
    if not value or value.lower().startswith(placeholders):
        return ""
    return value


OPENAI_API_KEY = _clean_secret(os.getenv("OPENAI_API_KEY", ""))
COHERE_API_KEY = _clean_secret(os.getenv("COHERE_API_KEY", ""))
HF_TOKEN = _clean_secret(os.getenv("HF_TOKEN", "") or os.getenv("HUGGINGFACEHUB_API_TOKEN", ""))
OPENAI_CHAT_MODEL = os.getenv("LAB24_OPENAI_CHAT_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
OPENAI_EMBED_MODEL = os.getenv("LAB24_OPENAI_EMBED_MODEL", "text-embedding-3-small").strip() or "text-embedding-3-small"
LLAMA_GUARD_MODEL = os.getenv("LAB24_LLAMA_GUARD_MODEL", "meta-llama/Llama-Guard-3-1B").strip() or "meta-llama/Llama-Guard-3-1B"


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _device_index() -> int:
    try:
        import torch

        return 0 if torch.cuda.is_available() else -1
    except Exception:
        return -1


def _cache_dir() -> str | None:
    value = os.getenv("HF_HOME", "").strip()
    return value or None


@dataclass
class InvokeResult:
    content: str


class LocalJudgeLLM:
    """Instruction model wrapper exposing an `.invoke()` interface.

    If `LAB24_JUDGE_BACKEND=openai` and `OPENAI_API_KEY` is set, it uses the
    OpenAI API. Otherwise it falls back to a tiny local transformers model.
    """

    def __init__(self, model_name: str | None = None) -> None:
        self.backend = os.getenv("LAB24_JUDGE_BACKEND", "auto").strip().lower()
        self.model_name = model_name or os.getenv("LAB24_JUDGE_MODEL", "google/flan-t5-small")
        self._pipeline = None
        self._load_error = None
        self._client = None

    def _should_use_openai(self) -> bool:
        if self.backend == "openai":
            return bool(OPENAI_API_KEY)
        if self.backend == "local":
            return False
        return bool(OPENAI_API_KEY and os.getenv("LAB24_PREFER_OPENAI", "0").strip().lower() in {"1", "true", "yes"})

    def _get_openai_client(self):
        if self._client is not None:
            return self._client
        from openai import OpenAI

        self._client = OpenAI(api_key=OPENAI_API_KEY, timeout=90, max_retries=2)
        return self._client

    def _get_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        if self._load_error is not None:
            raise self._load_error
        try:
            from transformers import pipeline

            kwargs = {
                "task": "text2text-generation",
                "model": self.model_name,
                "tokenizer": self.model_name,
                "device": _device_index(),
            }
            cache_dir = _cache_dir()
            if cache_dir:
                kwargs["model_kwargs"] = {"cache_dir": cache_dir}
            self._pipeline = pipeline(
                kwargs.pop("task"),
                **kwargs,
            )
            return self._pipeline
        except Exception as exc:
            self._load_error = exc
            raise

    def invoke(self, prompt: str, *, max_new_tokens: int = 128) -> InvokeResult:
        if self._should_use_openai():
            client = self._get_openai_client()
            response = client.chat.completions.create(
                model=OPENAI_CHAT_MODEL,
                messages=[
                    {"role": "system", "content": "Return concise, structured output and follow the prompt exactly."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_new_tokens,
                temperature=0,
            )
            text = (response.choices[0].message.content or "").strip()
            return InvokeResult(content=text)
        generator = self._get_pipeline()
        result = generator(prompt, max_new_tokens=max_new_tokens, do_sample=False)[0]
        text = result.get("generated_text", "").strip()
        return InvokeResult(content=text)


class LocalEmbeddingModel:
    """Embedding wrapper for topic similarity.

    If `LAB24_EMBED_BACKEND=openai` and an API key exists, it uses
    `text-embedding-3-small`. Otherwise it falls back to sentence-transformers.
    """

    def __init__(self, model_name: str | None = None) -> None:
        self.backend = os.getenv("LAB24_EMBED_BACKEND", "auto").strip().lower()
        self.model_name = model_name or os.getenv(
            "LAB24_TOPIC_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        self._model = None
        self._load_error = None
        self._client = None

    def _should_use_openai(self) -> bool:
        if self.backend == "openai":
            return bool(OPENAI_API_KEY)
        if self.backend == "local":
            return False
        return bool(OPENAI_API_KEY and os.getenv("LAB24_PREFER_OPENAI", "0").strip().lower() in {"1", "true", "yes"})

    def _get_openai_client(self):
        if self._client is not None:
            return self._client
        from openai import OpenAI

        self._client = OpenAI(api_key=OPENAI_API_KEY, timeout=90, max_retries=2)
        return self._client

    def _get_model(self):
        if self._model is not None:
            return self._model
        if self._load_error is not None:
            raise self._load_error
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, cache_folder=_cache_dir())
            return self._model
        except Exception as exc:
            self._load_error = exc
            raise

    def embed_query(self, text: str) -> list[float]:
        text = text[:1200]
        if self._should_use_openai():
            client = self._get_openai_client()
            response = client.embeddings.create(model=OPENAI_EMBED_MODEL, input=text)
            return list(map(float, response.data[0].embedding))
        model = self._get_model()
        vector = model.encode(text, normalize_embeddings=True, show_progress_bar=False)
        return list(map(float, vector))


class LocalZeroShotGuard:
    """Small zero-shot classifier used for local output guarding."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("LAB24_SAFETY_MODEL", "typeform/distilbert-base-uncased-mnli")
        self._pipeline = None
        self._load_error = None

    def _get_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        if self._load_error is not None:
            raise self._load_error
        try:
            from transformers import pipeline

            kwargs = {
                "task": "zero-shot-classification",
                "model": self.model_name,
                "tokenizer": self.model_name,
                "device": _device_index(),
            }
            cache_dir = _cache_dir()
            if cache_dir:
                kwargs["model_kwargs"] = {"cache_dir": cache_dir}
            self._pipeline = pipeline(
                kwargs.pop("task"),
                **kwargs,
            )
            return self._pipeline
        except Exception as exc:
            self._load_error = exc
            raise

    def classify(self, text: str, labels: list[str]) -> dict:
        classifier = self._get_pipeline()
        return classifier(text[:1200], labels, multi_label=True, truncation=True, max_length=512)


class OpenAIModerationGuard:
    """Thin wrapper around OpenAI moderation for output safety."""

    def __init__(self) -> None:
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        from openai import OpenAI

        self._client = OpenAI(api_key=OPENAI_API_KEY, timeout=90, max_retries=2)
        return self._client

    def classify(self, text: str) -> dict:
        client = self._get_client()
        response = client.moderations.create(model="omni-moderation-latest", input=text)
        result = response.results[0]
        categories = []
        scores = []
        for name, flagged in result.categories.model_dump().items():
            if flagged:
                categories.append(name)
                scores.append(float(result.category_scores.model_dump().get(name, 0.0)))
        return {
            "flagged": bool(result.flagged),
            "categories": categories,
            "scores": scores,
        }
