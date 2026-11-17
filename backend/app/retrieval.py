"""Hybrid local retrieval: BM25 lexical search + embedding vector search.

Results from the two retrievers are merged with Reciprocal Rank Fusion (RRF),
which is scale-free and needs no score calibration between BM25 and cosine.
The in-memory index is rebuilt only when the persisted embedding signature
changes, so repeated analyses do not rescan or recompute the corpus.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .database import index_signature, load_index_records
from .similarity.lexical import tokenize

logger = logging.getLogger(__name__)


class BM25:
    """Compact Okapi BM25 implementation over pre-tokenised passages."""

    def __init__(self, corpus: Iterable[Iterable[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents: list[list[str]] = [list(tokens) for tokens in corpus]
        self.doc_lengths = [len(tokens) for tokens in self.documents]
        self.average_length = (
            sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        )
        self.term_frequencies: list[Counter] = [Counter(tokens) for tokens in self.documents]
        self.document_frequency: Counter = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, frequencies in enumerate(self.term_frequencies):
            for term, frequency in frequencies.items():
                self.document_frequency[term] += 1
                self.postings[term].append((index, frequency))
        total = len(self.documents)
        self.idf = {
            term: math.log(1.0 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in self.document_frequency.items()
        }

    def get_scores(self, query_tokens: Iterable[str]) -> np.ndarray:
        scores = np.zeros(len(self.documents), dtype=np.float32)
        if not self.documents or self.average_length == 0:
            return scores
        for token in query_tokens:
            postings = self.postings.get(token)
            if not postings:
                continue
            idf = self.idf[token]
            for document_index, frequency in postings:
                length = self.doc_lengths[document_index]
                denominator = frequency + self.k1 * (
                    1.0 - self.b + self.b * length / self.average_length
                )
                scores[document_index] += idf * (frequency * (self.k1 + 1.0)) / denominator
        return scores


@dataclass
class IndexedChunk:
    chunk_id: str
    document_id: str
    document_name: str
    text: str
    normalized_text: str
    start_offset: int
    end_offset: int
    page: int | None
    language: str | None
    vector: np.ndarray


@dataclass
class RetrievalHit:
    chunk: IndexedChunk
    score: float
    bm25_score: float
    vector_score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None

    def as_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "document_id": self.chunk.document_id,
            "document_name": self.chunk.document_name,
            "text": self.chunk.text,
            "score": round(self.score, 6),
            "bm25_score": round(self.bm25_score, 6),
            "vector_score": round(self.vector_score, 6),
            "page": self.chunk.page,
            "language": self.chunk.language,
        }


class LocalIndex:
    """Thread-safe, lazily refreshed hybrid index over library documents."""

    RRF_K = 60

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._signature: str | None = None
        self._model: str | None = None
        self._chunks: list[IndexedChunk] = []
        self._chunk_ids: list[str] = []
        self._bm25: BM25 | None = None
        self._matrix: np.ndarray | None = None

    @property
    def size(self) -> int:
        return len(self._chunks)

    def invalidate(self) -> None:
        with self._lock:
            self._signature = None

    def refresh(self, model: str, force: bool = False) -> None:
        with self._lock:
            signature = index_signature(model)
            if not force and self._signature == signature and self._model == model:
                return
            records = load_index_records(model)
            chunks: list[IndexedChunk] = []
            vectors: list[np.ndarray] = []
            for record in records:
                dimension = int(record.get("dimension") or 0)
                if dimension <= 0:
                    continue
                vector = np.frombuffer(record["vector"], dtype=np.float32)
                if vector.shape[0] != dimension:
                    continue
                chunks.append(
                    IndexedChunk(
                        chunk_id=record["chunk_id"],
                        document_id=record["document_id"],
                        document_name=record.get("document_name") or "",
                        text=record["text"],
                        normalized_text=record["normalized_text"],
                        start_offset=record["start_offset"],
                        end_offset=record["end_offset"],
                        page=record.get("page"),
                        language=record.get("language"),
                        vector=vector,
                    )
                )
                vectors.append(vector)
            self._chunks = chunks
            self._chunk_ids = [chunk.chunk_id for chunk in chunks]
            self._bm25 = BM25(
                tokenize(chunk.normalized_text, chunk.language, remove_stopwords=False)
                for chunk in chunks
            )
            if vectors:
                matrix = np.vstack(vectors).astype(np.float32)
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                self._matrix = matrix / norms
            else:
                self._matrix = None
            self._signature = signature
            self._model = model
            logger.info("Local index refreshed: %d chunks (signature %s)", len(chunks), signature)

    def search(
        self,
        query_text: str,
        query_vector: np.ndarray,
        *,
        model: str,
        top_k: int = 25,
        exclude_document_id: str | None = None,
    ) -> list[RetrievalHit]:
        with self._lock:
            self.refresh(model)
            if not self._chunks or self._bm25 is None:
                return []
            query_tokens = tokenize(query_text, None, remove_stopwords=True)
            bm25_scores = self._bm25.get_scores(query_tokens)
            vector_scores = (
                self._matrix @ np.asarray(query_vector, dtype=np.float32)
                if self._matrix is not None
                else np.zeros(len(self._chunks), dtype=np.float32)
            )

            allowed = [
                index
                for index, chunk in enumerate(self._chunks)
                if not exclude_document_id or chunk.document_id != exclude_document_id
            ]
            if not allowed:
                return []
            candidate_count = min(max(top_k * 3, top_k), len(allowed))
            bm25_ranking = sorted(
                (index for index in allowed if bm25_scores[index] > 0),
                key=lambda index: float(bm25_scores[index]),
                reverse=True,
            )[:candidate_count]
            vector_ranking = sorted(
                allowed,
                key=lambda index: float(vector_scores[index]),
                reverse=True,
            )[:candidate_count]

            bm25_rank = {index: rank for rank, index in enumerate(bm25_ranking, start=1)}
            vector_rank = {index: rank for rank, index in enumerate(vector_ranking, start=1)}
            fused: dict[int, float] = defaultdict(float)
            for index, rank in bm25_rank.items():
                fused[index] += 1.0 / (self.RRF_K + rank)
            for index, rank in vector_rank.items():
                fused[index] += 1.0 / (self.RRF_K + rank)

            ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:top_k]
            return [
                RetrievalHit(
                    chunk=self._chunks[index],
                    score=score,
                    bm25_score=float(bm25_scores[index]),
                    vector_score=float(vector_scores[index]),
                    bm25_rank=bm25_rank.get(index),
                    vector_rank=vector_rank.get(index),
                )
                for index, score in ranked
            ]


_INDEX = LocalIndex()


def get_local_index() -> LocalIndex:
    return _INDEX
