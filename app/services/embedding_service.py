from __future__ import annotations

from collections.abc import Sequence
import hashlib
import re
from typing import Any

import numpy as np

from app.config import settings

HASHING_EMBEDDING_DIM = 256
NGRAM_SIZE = 2
WHITESPACE_PATTERN = re.compile(r"\s+")
EMPTY_TEXT_TOKEN = "__empty__"
PROVIDER_LOCAL = "local"
PROVIDER_HASHING = "hashing"

_local_model: Any | None = None


def embed_text(text: str) -> np.ndarray:
    """Encode a single text into a normalized vector."""
    return embed_texts([text])[0]


def embed_query(question: str) -> np.ndarray:
    """Encode a user question for retrieval."""
    provider = settings.embedding_provider.lower().strip()
    if provider == PROVIDER_LOCAL:
        query_text = f"{settings.embedding_query_prefix}{question}"
        return embed_texts([query_text])[0]
    return embed_text(question)


def embed_texts(texts: Sequence[str]) -> np.ndarray:
    """Encode texts with the configured embedding provider."""
    provider = settings.embedding_provider.lower().strip()
    if provider == PROVIDER_HASHING:
        return _embed_texts_with_hashing(texts)
    if provider == PROVIDER_LOCAL:
        return _embed_texts_with_local_model(texts)
    raise ValueError(f"unsupported embedding provider: {settings.embedding_provider}")


def _embed_texts_with_local_model(texts: Sequence[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    model = _get_local_model()
    encoded = model.encode(
        [_normalize_text(text) for text in texts],
        batch_size=settings.embedding_batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(encoded, dtype=np.float32)


def _get_local_model() -> Any:
    global _local_model
    if _local_model is not None:
        return _local_model

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required when EMBEDDING_PROVIDER=local. "
            "Install it with: pip install sentence-transformers"
        ) from exc

    _local_model = SentenceTransformer(settings.embedding_model)
    return _local_model


def _embed_texts_with_hashing(texts: Sequence[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, HASHING_EMBEDDING_DIM), dtype=np.float32)

    matrix = np.zeros((len(texts), HASHING_EMBEDDING_DIM), dtype=np.float32)
    for row_index, text in enumerate(texts):
        matrix[row_index] = _embed_cleaned_text_with_hashing(_normalize_text(text))

    return matrix


def _embed_cleaned_text_with_hashing(text: str) -> np.ndarray:
    vector = np.zeros(HASHING_EMBEDDING_DIM, dtype=np.float32)
    grams = _build_ngrams(text)
    for gram in grams:
        digest = hashlib.sha1(gram.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % HASHING_EMBEDDING_DIM
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign

    norm = np.linalg.norm(vector)
    if norm > 0:
        vector /= norm
    return vector


def _normalize_text(text: str) -> str:
    cleaned = WHITESPACE_PATTERN.sub(" ", text.strip())
    return cleaned if cleaned else EMPTY_TEXT_TOKEN


def _build_ngrams(text: str) -> list[str]:
    if len(text) <= NGRAM_SIZE:
        return [text]

    return [text[index : index + NGRAM_SIZE] for index in range(len(text) - NGRAM_SIZE + 1)]
