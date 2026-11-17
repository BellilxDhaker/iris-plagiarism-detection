"""Embedding providers with graceful CPU-only fallback.

The production provider is ``sentence-transformers/paraphrase-multilingual-
MiniLM-L12-v2`` (multilingual and cross-lingual).  When that optional stack is
not installed, a deterministic hashing encoder keeps the pipeline runnable and
clearly labels itself in every result so results are never misrepresented.
"""

from __future__ import annotations

import hashlib
import logging
import re
from functools import lru_cache
from typing import Protocol, Sequence

import numpy as np

from .config import Settings, get_settings

logger = logging.getLogger(__name__)
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


class EmbeddingProvider(Protocol):
    backend: str
    model_name: str
    dimension: int

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        ...


class HashingEmbeddingProvider:
    """Deterministic feature-hashing encoder (word + character n-grams).

    This is a *fallback*, not a semantic model.  It is useful for tests,
    offline development, and CPU-only environments.  Cross-lingual semantic
    behaviour requires the sentence-transformers provider.
    """

    backend = "hashing"
    model_name = "hashing-ngram-v1"
    dimension = 384

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _features(self, text: str) -> list[tuple[str, float]]:
        lowered = text.lower()
        feature_weights: list[tuple[str, float]] = []
        tokens = _TOKEN_RE.findall(lowered)
        for token in tokens:
            feature_weights.append((f"w:{token}", 1.0))
        compact = " ".join(lowered.split())
        for size, weight in ((3, 0.5), (4, 0.35)):
            for index in range(max(0, len(compact) - size + 1)):
                gram = compact[index : index + size]
                if gram.strip():
                    feature_weights.append((f"c:{gram}", weight))
        return feature_weights

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, weight in self._features(text):
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                value = int.from_bytes(digest, "little")
                index = value % self.dimension
                sign = 1.0 if (value >> 63) & 1 else -1.0
                matrix[row, index] += sign * weight
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (matrix / norms).astype(np.float32)


class SentenceTransformerEmbeddingProvider:
    """Batched multilingual sentence embeddings loaded once per process."""

    backend = "sentence-transformers"

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self._requested_device = device
        self._batch_size = max(1, batch_size)
        self._model = None
        self._device = "cpu"
        self.dimension = 384

    def _load(self):
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer  # type: ignore

        device = self._requested_device
        if device == "auto":
            try:
                import torch  # type: ignore

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self._device = device
        logger.info("Loading embedding model %s on %s", self.model_name, device)
        self._model = SentenceTransformer(self.model_name, device=device)
        try:
            self.dimension = int(self._model.get_sentence_embedding_dimension())
        except Exception:
            self.dimension = 384
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        model = self._load()
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = model.encode(
            list(texts),
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def create_provider(settings: Settings | None = None) -> EmbeddingProvider:
    settings = settings or get_settings()
    backend = (settings.embedding_backend or "auto").lower()

    if backend in {"hashing", "fallback"}:
        return HashingEmbeddingProvider()

    if backend in {"sentence-transformers", "sentence_transformers", "st", "auto"}:
        try:
            provider = SentenceTransformerEmbeddingProvider(
                settings.embedding_model,
                device=settings.embedding_device,
                batch_size=settings.embedding_batch_size,
            )
            provider._load()
            return provider
        except Exception as exc:
            if backend == "auto":
                logger.warning(
                    "Falling back to hashing embeddings because the multilingual "
                    "sentence-transformer could not be loaded: %s",
                    exc,
                )
                return HashingEmbeddingProvider()
            raise RuntimeError(
                "The requested sentence-transformers provider is unavailable. "
                "Install backend/requirements-ml.txt or switch IRIS_EMBEDDING_BACKEND."
            ) from exc

    raise ValueError(f"Unknown IRIS_EMBEDDING_BACKEND value: {backend}")


@lru_cache(maxsize=4)
def _cached_provider(backend: str, model: str, device: str, batch_size: int):
    class _Settings:
        embedding_backend = backend
        embedding_model = model
        embedding_device = device
        embedding_batch_size = batch_size

    return create_provider(_Settings())  # type: ignore[arg-type]


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    settings = settings or get_settings()
    return _cached_provider(
        settings.embedding_backend,
        settings.embedding_model,
        settings.embedding_device,
        settings.embedding_batch_size,
    )


def reset_embedding_provider_cache() -> None:
    _cached_provider.cache_clear()


def embed_chunks(texts: Sequence[str], provider: EmbeddingProvider) -> np.ndarray:
    if not texts:
        return np.zeros((0, provider.dimension), dtype=np.float32)
    vectors = provider.encode(texts)
    return np.asarray(vectors, dtype=np.float32)


def encode_one(text: str, provider: EmbeddingProvider) -> np.ndarray:
    return embed_chunks([text], provider)[0]
