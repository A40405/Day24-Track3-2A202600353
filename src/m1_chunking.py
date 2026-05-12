"""Module 1: Advanced chunking strategies for Vietnamese RAG."""

import glob
import math
import os
import re
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_DIR, EMBEDDING_MODEL, HIERARCHICAL_CHILD_SIZE, HIERARCHICAL_PARENT_SIZE, SEMANTIC_THRESHOLD


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    parent_id: str | None = None


def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
    """Load normalized Markdown documents from data/processed/."""
    docs = []
    processed_dir = os.path.join(data_dir, "processed")
    for fp in sorted(glob.glob(os.path.join(processed_dir, "*.md"))):
        text = _read_document(fp)
        if text.strip():
            docs.append({"text": text, "metadata": {"source": os.path.basename(fp)}})
    if not docs:
        raise FileNotFoundError(
            f"No processed Markdown files found in {processed_dir}. "
            "Run: python src/ingest.py"
        )
    return docs


def chunk_basic(text: str, chunk_size: int = 500, metadata: dict | None = None) -> list[Chunk]:
    """Basic paragraph chunking baseline."""
    metadata = metadata or {}
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) > chunk_size and current:
            chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
            current = ""
        current += para + "\n\n"
    if current.strip():
        chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
    return chunks


def chunk_semantic(
    text: str,
    threshold: float = SEMANTIC_THRESHOLD,
    metadata: dict | None = None,
) -> list[Chunk]:
    """Group neighboring sentences when their lexical semantics are close."""
    metadata = metadata or {}
    sentences = _sent_tokenize(text)
    if not sentences:
        return []
    embeddings = _sentence_embeddings(sentences)

    chunks: list[Chunk] = []
    max_chunk_size = max(500, HIERARCHICAL_CHILD_SIZE * 2)
    current = [sentences[0]]
    for sentence_index, sentence in enumerate(sentences[1:], start=1):
        similarity = _cosine(embeddings[sentence_index - 1], embeddings[sentence_index])
        next_size = len(" ".join(current)) + len(sentence) + 1
        if (similarity < threshold and current) or next_size > max_chunk_size:
            chunks.append(_semantic_chunk(current, metadata, len(chunks), threshold))
            current = []
        current.append(sentence)

    if current:
        chunks.append(_semantic_chunk(current, metadata, len(chunks), threshold))
    return chunks


def chunk_hierarchical(
    text: str,
    parent_size: int = HIERARCHICAL_PARENT_SIZE,
    child_size: int = HIERARCHICAL_CHILD_SIZE,
    metadata: dict | None = None,
) -> tuple[list[Chunk], list[Chunk]]:
    """Create parent chunks for context and child chunks for precise retrieval."""
    metadata = metadata or {}
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs and text.strip():
        paragraphs = [text.strip()]

    parents: list[Chunk] = []
    current = ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 > parent_size:
            _append_parent(current, parents, metadata)
            current = ""
        current = f"{current}\n\n{para}".strip()
    if current:
        _append_parent(current, parents, metadata)

    children: list[Chunk] = []
    for parent in parents:
        parent_id = parent.metadata["parent_id"]
        for child_index, child_text in enumerate(_split_by_size(parent.text, child_size)):
            children.append(
                Chunk(
                    text=child_text,
                    metadata={
                        **metadata,
                        "method": "hierarchical",
                        "strategy": "hierarchical",
                        "chunk_type": "child",
                        "parent_id": parent_id,
                        "child_id": f"{parent_id}_child_{child_index}",
                        "chunk_index": len(children),
                        "parent_text": parent.text,
                    },
                    parent_id=parent_id,
                )
            )
    return parents, children


def chunk_structure_aware(text: str, metadata: dict | None = None) -> list[Chunk]:
    """Chunk markdown by header-defined sections."""
    metadata = metadata or {}
    header_re = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
    matches = list(header_re.finditer(text))
    if not matches:
        return [
            Chunk(text=c.text, metadata={**c.metadata, "method": "structure_aware", "strategy": "structure"})
            for c in chunk_basic(text, metadata=metadata)
        ]

    chunks: list[Chunk] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        chunks.append(
            Chunk(
                text=preamble,
                metadata={
                    **metadata,
                    "method": "structure_aware",
                    "strategy": "structure",
                    "section": "preamble",
                    "level": 0,
                    "chunk_index": 0,
                },
            )
        )

    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        section_text = text[match.start() : end].strip()
        if not section_text:
            continue
        chunks.append(
            Chunk(
                text=section_text,
                metadata={
                    **metadata,
                    "method": "structure_aware",
                    "strategy": "structure",
                    "section": match.group(2).strip(),
                    "level": len(match.group(1)),
                    "chunk_index": len(chunks),
                },
            )
        )
    return chunks


def compare_strategies(documents: list[dict]) -> dict:
    """Run all strategies and return compact size statistics."""
    buckets: dict[str, list[Chunk]] = {"basic": [], "semantic": [], "hierarchical": [], "structure": []}
    for doc in documents:
        text = doc.get("text", "")
        metadata = doc.get("metadata", {})
        buckets["basic"].extend(chunk_basic(text, metadata=metadata))
        buckets["semantic"].extend(chunk_semantic(text, metadata=metadata))
        _, children = chunk_hierarchical(text, metadata=metadata)
        buckets["hierarchical"].extend(children)
        buckets["structure"].extend(chunk_structure_aware(text, metadata=metadata))
    return {name: _stats(chunks, name) for name, chunks in buckets.items()}


def _sent_tokenize(text: str) -> list[str]:
    from underthesea import sent_tokenize

    return [s.strip() for s in sent_tokenize(text) if s.strip()]


def _sentence_embeddings(sentences: list[str]) -> list[list[float]]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)
    encoded = model.encode(sentences, normalize_embeddings=True)
    return [list(map(float, vector)) for vector in encoded]


def _read_document(path: str) -> str:
    if path.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader

            reader = PdfReader(path)
            extracted = "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
            if not extracted:
                raise ValueError(f"No extractable text found in PDF: {path}. Add OCR text or use a text-based PDF.")
            return extracted
        except Exception as exc:
            raise RuntimeError(f"Failed to extract PDF text from {path}") from exc
    with open(path, encoding="utf-8") as f:
        return f.read()


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _semantic_chunk(sentences: list[str], metadata: dict, index: int, threshold: float) -> Chunk:
    return Chunk(
        text=" ".join(sentences).strip(),
        metadata={
            **metadata,
            "method": "semantic",
            "strategy": "semantic",
            "chunk_index": index,
            "similarity_threshold": threshold,
        },
    )


def _append_parent(text: str, parents: list[Chunk], metadata: dict) -> None:
    parent_id = f"parent_{len(parents)}"
    parents.append(
        Chunk(
            text=text.strip(),
            metadata={
                **metadata,
                "method": "hierarchical",
                "strategy": "hierarchical",
                "chunk_type": "parent",
                "parent_id": parent_id,
                "chunk_index": len(parents),
            },
            parent_id=parent_id,
        )
    )


def _split_by_size(text: str, size: int) -> list[str]:
    parts: list[str] = []
    current = ""
    for sentence in _sent_tokenize(text) or [text]:
        if current and len(current) + len(sentence) + 1 > size:
            parts.append(current.strip())
            current = ""
        if len(sentence) > size:
            parts.extend(sentence[i : i + size].strip() for i in range(0, len(sentence), size) if sentence[i : i + size].strip())
        else:
            current = f"{current} {sentence}".strip()
    if current.strip():
        parts.append(current.strip())
    return parts


def _stats(chunks: list[Chunk], strategy: str) -> dict:
    sizes = [len(c.text) for c in chunks]
    if not sizes:
        return {"strategy": strategy, "num_chunks": 0, "avg_size": 0, "avg_length": 0, "min_size": 0, "max_size": 0}
    avg = sum(sizes) / len(sizes)
    return {
        "strategy": strategy,
        "num_chunks": len(chunks),
        "avg_size": avg,
        "avg_length": avg,
        "min_size": min(sizes),
        "max_size": max(sizes),
    }


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")
    for name, stats in compare_strategies(docs).items():
        print(f"  {name}: {stats}")
