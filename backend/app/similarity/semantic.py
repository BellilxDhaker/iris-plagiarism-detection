"""Semantic similarity using a pluggable multilingual embedding provider."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SemanticResult:
    score: float | None
    backend: str
    model: str | None
    error: str | None = None

    def as_dict(self) -> dict:
        return {
            "score": None if self.score is None else round(self.score, 6),
            "backend": self.backend,
            "model": self.model,
            "error": self.error,
        }


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(vector_a))
    norm_b = float(np.linalg.norm(vector_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    value = float(np.dot(vector_a, vector_b) / (norm_a * norm_b))
    return max(0.0, min(1.0, value))


def compare_semantic(
    text_a: str,
    text_b: str,
    provider,
    *,
    vector_a: np.ndarray | None = None,
    vector_b: np.ndarray | None = None,
) -> SemanticResult:
    backend = getattr(provider, "backend", "unknown")
    model = getattr(provider, "model_name", None)
    if not text_a.strip() or not text_b.strip():
        return SemanticResult(score=0.0, backend=backend, model=model)
    try:
        if vector_a is None or vector_b is None:
            vectors = provider.encode([text_a, text_b])
            vector_a = np.asarray(vectors[0], dtype=np.float32)
            vector_b = np.asarray(vectors[1], dtype=np.float32)
        score = cosine_similarity(
            np.asarray(vector_a, dtype=np.float32),
            np.asarray(vector_b, dtype=np.float32),
        )
        return SemanticResult(score=score, backend=backend, model=model)
    except Exception as exc:  # never fabricate a component score
        return SemanticResult(score=None, backend=backend, model=model, error=str(exc))
