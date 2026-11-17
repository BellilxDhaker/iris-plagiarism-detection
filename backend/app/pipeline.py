"""End-to-end analysis orchestration.

The pipeline is deliberately independent from FastAPI: it can be invoked from
notebooks or scripts.  The API only schedules ``run_analysis_job``.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np

from . import database as db
from .config import Settings, get_settings
from .embeddings import get_embedding_provider
from .languages import detect_language, guess_language_pair, language_name
from .matching import (
    PairScore,
    coverage,
    document_similarity,
    merge_span_matches,
    score_pair,
    union_length,
)
from .preprocessing import Chunk, SegmentationConfig, normalize_text, segment_document
from .retrieval import BM25, LocalIndex, get_local_index
from .similarity.lexical import tokenize
from .websearch import (
    NullSearchProvider,
    SearchProvider,
    WebPage,
    fetch_page,
    get_search_provider,
    queries_from_text,
)

logger = logging.getLogger(__name__)

MAX_COMPARISONS = 4000
MAX_MATCHES_PER_SOURCE = 40


@dataclass
class SubmittedChunk:
    chunk: Chunk
    vector: np.ndarray


class AnalysisError(RuntimeError):
    """Raised for unrecoverable analysis failures."""


def run_analysis_job(analysis_id: str) -> None:
    """Background entry point used by FastAPI and the CLI."""

    pipeline = AnalysisPipeline()
    try:
        pipeline.run(analysis_id)
    except Exception as exc:  # pragma: no cover - logged and persisted
        logger.exception("Analysis %s failed", analysis_id)
        message = str(exc)[:2000] or exc.__class__.__name__
        db.update_analysis(
            analysis_id,
            status="failed",
            progress=0,
            error=message,
            message="Analysis failed.",
            finished=True,
        )


class AnalysisPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        provider=None,
        search_provider: SearchProvider | None = None,
        index: LocalIndex | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider = provider or get_embedding_provider(self.settings)
        self.search_provider = search_provider or get_search_provider(self.settings)
        self.index = index or get_local_index()

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #

    def run(self, analysis_id: str) -> dict[str, Any]:
        started = time.perf_counter()
        analysis = db.get_analysis(analysis_id)
        if not analysis:
            raise AnalysisError(f"Analysis {analysis_id} does not exist.")
        if analysis["status"] in {"completed", "processing"}:
            return analysis

        db.update_analysis(
            analysis_id,
            status="processing",
            progress=5,
            message="Loading document",
            started=True,
            error="",
        )

        document = db.get_document(analysis["document_id"]) if analysis.get("document_id") else None
        if not document:
            raise AnalysisError("The submitted document could not be loaded.")

        original_text: str = document["original_text"]
        requested_language = analysis.get("requested_language")
        language = requested_language or document.get("language") or detect_language(original_text)
        options = analysis.get("options") or {}
        segmentation = SegmentationConfig(
            target_chars=int(options.get("chunk_target_chars", self.settings.chunk_target_chars)),
            overlap_chars=int(options.get("chunk_overlap_chars", self.settings.chunk_overlap_chars)),
            min_chars=int(options.get("chunk_min_chars", self.settings.chunk_min_chars)),
            max_chars=int(options.get("chunk_max_chars", self.settings.chunk_max_chars)),
        )
        passage_threshold = float(options.get("passage_threshold", self.settings.passage_threshold))
        candidate_threshold = float(options.get("candidate_threshold", self.settings.candidate_threshold))
        top_k = int(options.get("top_k_candidates", self.settings.top_k_candidates))

        normalized = normalize_text(original_text, language)
        submitted_chunks = self._submitted_chunks(document["id"], original_text, normalized, language, segmentation)
        submitted_vectors = self._embed_submitted(submitted_chunks, document["id"])

        mode = analysis.get("mode", "combined")
        db.update_analysis(analysis_id, progress=20, message="Indexing local library")
        limitations: list[str] = []
        self._ensure_library_embeddings(limitations)

        results: list[dict[str, Any]] = []
        web_report: list[dict[str, Any]] = []
        stats_extra: dict[str, Any] = {}
        comparison_budget = {"used": 0, "capped": False}

        if mode in {"local", "combined"}:
            db.update_analysis(analysis_id, progress=35, message="Retrieving local candidates")
            results.extend(
                self._analyze_local(
                    submitted_chunks,
                    submitted_vectors,
                    document["id"],
                    original_text,
                    passage_threshold,
                    candidate_threshold,
                    top_k,
                    comparison_budget,
                )
            )

        if mode in {"web", "combined"}:
            if isinstance(self.search_provider, NullSearchProvider):
                limitations.append(
                    "Internet discovery is not configured on this server "
                    "(set IRIS_WEB_PROVIDER and provider credentials). No web sources were checked."
                )
            else:
                db.update_analysis(analysis_id, progress=55, message="Discovering internet sources")
                web_results, web_report = self._analyze_web(
                    original_text,
                    language,
                    submitted_chunks,
                    submitted_vectors,
                    passage_threshold,
                    top_k,
                    comparison_budget,
                )
                results.extend(web_results)
                if web_report:
                    stats_extra["web_sources"] = web_report
                limitations.append(
                    "Internet discovery covers only the returned search results; it does not check the entire internet."
                )

        # Persist source results and evidence.
        db.update_analysis(analysis_id, progress=80, message="Persisting evidence")
        persisted = self._persist_results(analysis_id, results)

        stats = self._build_stats(
            original_text=original_text,
            language=language,
            submitted_chunks=submitted_chunks,
            results=persisted,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            mode=mode,
            passage_threshold=passage_threshold,
            candidate_threshold=candidate_threshold,
            comparison_budget=comparison_budget,
            extra=stats_extra,
        )
        stats["limitations"] = self._limitations(limitations, results)
        db.update_analysis(
            analysis_id,
            status="completed",
            progress=100,
            message="Analysis completed",
            stats=stats,
            finished=True,
            error="",
        )
        return db.get_analysis(analysis_id) or analysis

    # ------------------------------------------------------------------ #
    # Segmentation and embeddings
    # ------------------------------------------------------------------ #

    def _submitted_chunks(
        self,
        document_id: str,
        original_text: str,
        normalized,
        language: str | None,
        segmentation: SegmentationConfig,
    ) -> list[Chunk]:
        from .documents import _chunks_from_rows

        rows = db.get_chunks(document_id)
        if rows:
            chunks = _chunks_from_rows(rows)
            if chunks:
                return chunks
        chunks = segment_document(
            original_text,
            normalized,
            document_id,
            language,
            segmentation,
        )
        if not chunks:
            raise AnalysisError("The document could not be segmented into passages.")
        return chunks

    def _embed_submitted(self, chunks: Sequence[Chunk], document_id: str) -> dict[str, np.ndarray]:
        from .database import get_document_embeddings, save_embedding

        cached = get_document_embeddings(document_id, self.provider.model_name)
        vectors: dict[str, np.ndarray] = {}
        missing: list[Chunk] = []
        for chunk in chunks:
            if chunk.id in cached:
                vectors[chunk.id] = np.frombuffer(cached[chunk.id], dtype=np.float32)
            else:
                missing.append(chunk)
        if missing:
            computed = self.provider.encode([chunk.normalized_text for chunk in missing])
            for chunk, vector in zip(missing, computed):
                array = np.asarray(vector, dtype=np.float32)
                vectors[chunk.id] = array
                save_embedding(
                    chunk.id,
                    document_id,
                    self.provider.model_name,
                    int(array.shape[0]),
                    array.tobytes(),
                )
        return vectors

    def _ensure_library_embeddings(self, limitations: list[str]) -> None:
        from .documents import _chunks_from_rows, ensure_document_embeddings

        try:
            documents, _ = db.list_documents(origin="library", limit=10_000, offset=0)
            missing = 0
            for document in documents:
                chunks = _chunks_from_rows(db.get_chunks(document["id"]))
                if not chunks:
                    continue
                existing = db.get_document_embeddings(document["id"], self.provider.model_name)
                if len(existing) < len(chunks):
                    missing += 1
                    ensure_document_embeddings(document["id"], chunks, self.provider)
            if missing:
                limitations.append(
                    f"Embeddings were generated for {missing} library document(s) during this analysis."
                )
        except Exception as exc:
            logger.warning("Could not ensure library embeddings: %s", exc)

    # ------------------------------------------------------------------ #
    # Local candidate analysis
    # ------------------------------------------------------------------ #

    def _analyze_local(
        self,
        submitted_chunks: Sequence[Chunk],
        submitted_vectors: dict[str, np.ndarray],
        document_id: str,
        original_text: str,
        passage_threshold: float,
        candidate_threshold: float,
        top_k: int,
        comparison_budget: dict[str, Any],
    ) -> list[dict[str, Any]]:
        grouped: dict[str, dict[str, Any]] = {}
        score_cache: dict[tuple[str, str], PairScore] = {}

        for chunk in submitted_chunks:
            vector = submitted_vectors.get(chunk.id)
            if vector is None:
                continue
            hits = self.index.search(
                chunk.normalized_text,
                vector,
                model=self.provider.model_name,
                top_k=top_k,
                exclude_document_id=document_id,
            )
            for hit in hits:
                if self._budget_exhausted(comparison_budget):
                    break
                if hit.chunk.document_id == document_id:
                    continue
                pair = self._cached_pair(
                    score_cache,
                    chunk,
                    hit.chunk.chunk_id,
                    chunk.normalized_text,
                    hit.chunk.normalized_text,
                    chunk.language,
                    hit.chunk.language,
                    submitted_vectors.get(chunk.id),
                    hit.chunk.vector,
                )
                if pair is None:
                    continue
                if max(pair.fixed["score"], pair.adaptive["score"]) < passage_threshold:
                    continue
                source_key = f"local:{hit.chunk.document_id}"
                match = {
                    "submitted_start": chunk.start_offset,
                    "submitted_end": chunk.end_offset,
                    "submitted_text": chunk.text,
                    "source_start": hit.chunk.start_offset,
                    "source_end": hit.chunk.end_offset,
                    "source_text": hit.chunk.text,
                    "source_page": hit.chunk.page,
                    "language_a": chunk.language,
                    "language_b": hit.chunk.language,
                    "score_fixed": pair.fixed["score"],
                    "score_adaptive": pair.adaptive["score"],
                    "components": pair.as_dict(),
                }
                bucket = grouped.setdefault(
                    source_key,
                    {
                        "source_type": "local",
                        "source_document_id": hit.chunk.document_id,
                        "source_url": None,
                        "source_title": hit.chunk.document_name,
                        "source_language": hit.chunk.language,
                        "matches": [],
                        "retrieval": {"bm25": hit.bm25_score, "vector": hit.vector_score},
                    },
                )
                bucket["matches"].append(match)

        return self._finalize_grouped(grouped, original_text)

    # ------------------------------------------------------------------ #
    # Internet candidate analysis
    # ------------------------------------------------------------------ #

    def _analyze_web(
        self,
        original_text: str,
        language: str | None,
        submitted_chunks: Sequence[Chunk],
        submitted_vectors: dict[str, np.ndarray],
        passage_threshold: float,
        top_k: int,
        comparison_budget: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        queries = queries_from_text(original_text, max_queries=2)
        if not queries:
            return [], []

        hits = []
        for query in queries:
            hits.extend(self.search_provider.search(query, self.settings.web_max_results))
        seen: set[str] = set()
        unique_hits = []
        for hit in hits:
            if not hit.url or hit.url in seen:
                continue
            seen.add(hit.url)
            unique_hits.append(hit)
        unique_hits = unique_hits[: self.settings.web_max_results]

        report: list[dict[str, Any]] = []
        grouped: dict[str, dict[str, Any]] = {}
        score_cache: dict[tuple[str, str], PairScore] = {}

        for hit in unique_hits:
            page = self._cached_page(hit.url)
            report.append(
                {
                    "url": page.url,
                    "status": page.status,
                    "error": page.error,
                    "provider": hit.provider,
                    "title": page.title or hit.title,
                }
            )
            if page.status != "retrieved" or not page.text:
                continue
            page_language = detect_language(page.text)
            normalized = normalize_text(page.text, page_language)
            page_id = "web-" + hashlib.sha1(page.url.encode("utf-8")).hexdigest()[:20]
            page_chunks = segment_document(
                page.text,
                normalized,
                page_id,
                page_language,
                SegmentationConfig(
                    target_chars=self.settings.chunk_target_chars,
                    overlap_chars=self.settings.chunk_overlap_chars,
                    min_chars=self.settings.chunk_min_chars,
                    max_chars=self.settings.chunk_max_chars,
                ),
            )
            if not page_chunks:
                continue
            vectors = self.provider.encode([chunk.normalized_text for chunk in page_chunks])
            matrix = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            matrix = matrix / norms
            bm25 = BM25(
                tokenize(chunk.normalized_text, page_language, remove_stopwords=True)
                for chunk in page_chunks
            )
            by_id = {chunk.id: chunk for chunk in page_chunks}

            for index, submitted in enumerate(submitted_chunks):
                query_vector = submitted_vectors.get(submitted.id)
                if query_vector is None:
                    continue
                candidates = _ephemeral_candidates(
                    submitted.normalized_text,
                    query_vector,
                    page_chunks,
                    matrix,
                    bm25,
                    top_k,
                )
                for rank, chunk_index in enumerate(candidates, start=1):
                    if self._budget_exhausted(comparison_budget):
                        break
                    candidate = by_id.get(page_chunks[chunk_index].id)
                    if candidate is None:
                        continue
                    pair = self._cached_pair(
                        score_cache,
                        submitted,
                        candidate.id,
                        submitted.normalized_text,
                        candidate.normalized_text,
                        submitted.language,
                        page_language,
                        query_vector,
                        matrix[chunk_index],
                    )
                    if pair is None:
                        continue
                    if max(pair.fixed["score"], pair.adaptive["score"]) < passage_threshold:
                        continue
                    source_key = f"internet:{page.url}"
                    bucket = grouped.setdefault(
                        source_key,
                        {
                            "source_type": "internet",
                            "source_document_id": None,
                            "source_url": page.url,
                            "source_title": page.title or hit.title,
                            "source_language": page_language,
                            "matches": [],
                            "retrieval": {"provider": hit.provider, "rank": rank},
                        },
                    )
                    bucket["matches"].append(
                        {
                            "submitted_start": submitted.start_offset,
                            "submitted_end": submitted.end_offset,
                            "submitted_text": submitted.text,
                            "source_start": candidate.start_offset,
                            "source_end": candidate.end_offset,
                            "source_text": candidate.text,
                            "source_page": candidate.page,
                            "language_a": submitted.language,
                            "language_b": page_language,
                            "score_fixed": pair.fixed["score"],
                            "score_adaptive": pair.adaptive["score"],
                            "components": pair.as_dict(),
                        }
                    )

        return self._finalize_grouped(grouped, original_text), report

    def _cached_page(self, url: str) -> WebPage:
        cached = db.get_web_source(url)
        if cached and cached.get("status") == "retrieved" and cached.get("text"):
            age_seconds = _age_seconds(cached.get("fetched_at"))
            if age_seconds is not None and age_seconds <= self.settings.web_cache_ttl_seconds:
                return WebPage(
                    url=cached["url"],
                    title=cached.get("title"),
                    text=cached["text"],
                    status="retrieved",
                    metadata=cached.get("metadata", {}),
                )
        page = fetch_page(url, self.settings)
        db.save_web_source(
            url=page.url,
            title=page.title,
            text=page.text,
            status=page.status,
            error=page.error,
            metadata=page.metadata,
        )
        return page

    # ------------------------------------------------------------------ #
    # Shared helpers
    # ------------------------------------------------------------------ #

    def _cached_pair(
        self,
        cache: dict[tuple[str, str], PairScore],
        submitted: Chunk,
        source_id: str,
        text_a: str,
        text_b: str,
        language_a: str | None,
        language_b: str | None,
        vector_a: np.ndarray | None,
        vector_b: np.ndarray | None,
    ) -> PairScore | None:
        key = (submitted.id, source_id)
        if key in cache:
            return cache[key]
        try:
            pair = score_pair(
                text_a,
                text_b,
                language_a,
                language_b,
                self.provider,
                settings=self.settings,
                vector_a=vector_a,
                vector_b=vector_b,
            )
        except Exception as exc:
            logger.warning("Pair scoring failed: %s", exc)
            return None
        cache[key] = pair
        return pair

    def _budget_exhausted(self, budget: dict[str, Any]) -> bool:
        budget["used"] += 1
        if budget["used"] > MAX_COMPARISONS:
            budget["capped"] = True
            return True
        return False

    def _finalize_grouped(
        self, grouped: dict[str, dict[str, Any]], original_text: str
    ) -> list[dict[str, Any]]:
        finalized: list[dict[str, Any]] = []
        total_length = max(1, len(original_text))
        for bucket in grouped.values():
            matches = merge_span_matches(bucket["matches"], original_text)
            matches = matches[:MAX_MATCHES_PER_SOURCE]
            if not matches:
                continue
            components = _aggregate_components(matches)
            finalized.append(
                {
                    **{key: value for key, value in bucket.items() if key != "matches"},
                    "matches": matches,
                    "components": components,
                    "score_fixed": components["fixed"],
                    "score_adaptive": components["adaptive"],
                    "match_count": len(matches),
                    "coverage": coverage(matches, total_length),
                }
            )
        finalized.sort(key=lambda item: item["score_adaptive"], reverse=True)
        return finalized

    def _persist_results(self, analysis_id: str, results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        persisted: list[dict[str, Any]] = []
        for result in results:
            result_id = db.save_analysis_result(
                analysis_id,
                {
                    "source_type": result["source_type"],
                    "source_document_id": result.get("source_document_id"),
                    "source_url": result.get("source_url"),
                    "source_title": result.get("source_title"),
                    "source_language": result.get("source_language"),
                    "score_fixed": result.get("score_fixed", 0.0),
                    "score_adaptive": result.get("score_adaptive", 0.0),
                    "components": result.get("components", {}),
                    "coverage": result.get("coverage", 0.0),
                    "match_count": result.get("match_count", 0),
                },
            )
            for match in result.get("matches", []):
                db.save_matched_passage(result_id, match)
            persisted.append({**result, "id": result_id})
        return persisted

    def _build_stats(
        self,
        *,
        original_text: str,
        language: str | None,
        submitted_chunks: Sequence[Chunk],
        results: Sequence[dict[str, Any]],
        elapsed_ms: float,
        mode: str,
        passage_threshold: float,
        candidate_threshold: float,
        comparison_budget: dict[str, Any],
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        all_matches = [match for result in results for match in result.get("matches", [])]
        source_matches: dict[str, list[dict[str, Any]]] = {
            result.get("source_document_id") or result.get("source_url") or str(index): result.get("matches", [])
            for index, result in enumerate(results)
        }
        document_signal = document_similarity(source_matches, max(1, len(original_text)))
        union = union_length(
            [(int(m["submitted_start"]), int(m["submitted_end"])) for m in all_matches]
        )
        component_values: dict[str, list[float]] = {"lexical": [], "semantic": [], "character": []}
        fixed_values: list[tuple[int, float]] = []
        adaptive_values: list[tuple[int, float]] = []
        for match in all_matches:
            components = match.get("components", {})
            length = max(1, int(match["submitted_end"]) - int(match["submitted_start"]))
            for name in component_values:
                value = _component_score(components, name)
                if value is not None:
                    component_values[name].append(value)
            fixed_values.append((length, float(match.get("score_fixed", 0.0))))
            adaptive_values.append((length, float(match.get("score_adaptive", 0.0))))

        language_pairs = sorted(
            {
                match.get("components", {}).get("language_pair")
                for match in all_matches
                if match.get("components", {}).get("language_pair")
            }
        )
        stats = {
            "overall_similarity": round(document_signal["similarity"], 6),
            "coverage": round(union / max(1, len(original_text)), 6),
            "matched_characters": union,
            "total_characters": len(original_text),
            "chunk_count": len(submitted_chunks),
            "match_count": len(all_matches),
            "source_count": len(results),
            "language": language,
            "language_name": language_name(language),
            "language_pair": language_pairs[0] if language_pairs else guess_language_pair(language, language),
            "language_pairs": language_pairs,
            "mode": mode,
            "component_means": {
                name: round(sum(values) / len(values), 6) if values else None
                for name, values in component_values.items()
            },
            "fixed_similarity": round(_weighted(fixed_values), 6),
            "adaptive_similarity": round(_weighted(adaptive_values), 6),
            "processing_ms": round(elapsed_ms, 3),
            "comparison_count": comparison_budget["used"],
            "comparison_cap_reached": comparison_budget["capped"],
            "embedding_backend": self.provider.backend,
            "embedding_model": self.provider.model_name,
            "search_provider": getattr(self.search_provider, "name", "none"),
            "thresholds": {
                "candidate": candidate_threshold,
                "passage": passage_threshold,
            },
            **extra,
        }
        return stats

    def _limitations(self, limitations: list[str], results: Sequence[dict[str, Any]]) -> list[str]:
        base = [
            "Similarity is evidence for human review, not proof of plagiarism.",
            "Absence of a detected match is not evidence of originality; only indexed sources were checked.",
        ]
        if self.provider.backend == "hashing":
            base.append(
                "Semantic comparison used the deterministic hashing fallback, not a multilingual "
                "sentence-transformer; cross-lingual paraphrases may be under-detected."
            )
        if not results:
            base.append("No source passed the configured passage threshold for this analysis.")
        return base + [item for item in limitations if item not in base]


# --------------------------------------------------------------------------- #
# Module helpers
# --------------------------------------------------------------------------- #


def _ephemeral_candidates(
    query_text: str,
    query_vector: np.ndarray,
    chunks: Sequence[Chunk],
    matrix: np.ndarray,
    bm25: BM25,
    top_k: int,
) -> list[int]:
    if not chunks:
        return []
    tokens = tokenize(query_text, None, remove_stopwords=True)
    lexical = bm25.get_scores(tokens)
    semantic = matrix @ np.asarray(query_vector, dtype=np.float32)
    candidate_count = min(max(top_k * 3, top_k), len(chunks))
    lexical_ranking = sorted(
        (index for index in range(len(chunks)) if lexical[index] > 0),
        key=lambda index: float(lexical[index]),
        reverse=True,
    )[:candidate_count]
    semantic_ranking = sorted(
        range(len(chunks)), key=lambda index: float(semantic[index]), reverse=True
    )[:candidate_count]
    fused: dict[int, float] = {}
    for rank, index in enumerate(lexical_ranking, start=1):
        fused[index] = fused.get(index, 0.0) + 1.0 / (60 + rank)
    for rank, index in enumerate(semantic_ranking, start=1):
        fused[index] = fused.get(index, 0.0) + 1.0 / (60 + rank)
    return [
        index
        for index, _ in sorted(fused.items(), key=lambda item: item[1], reverse=True)[:top_k]
    ]


def _component_score(components: dict[str, Any], name: str) -> float | None:
    value = components.get(name)
    if value is None:
        nested = components.get("components")
        if isinstance(nested, dict):
            value = nested.get(name)
    if isinstance(value, dict):
        value = value.get("score")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _aggregate_components(matches: Sequence[dict[str, Any]]) -> dict[str, Any]:
    weights: dict[str, list[float]] = {"lexical": [], "semantic": [], "character": []}
    fixed: list[tuple[int, float]] = []
    adaptive: list[tuple[int, float]] = []
    adaptive_weights: dict[str, float] = {}
    fixed_weights: dict[str, float] = {}
    for match in matches:
        components = match.get("components", {})
        length = max(1, int(match["submitted_end"]) - int(match["submitted_start"]))
        for name in weights:
            value = _component_score(components, name)
            if value is not None:
                weights[name].append(value)
        fixed.append((length, float(match.get("score_fixed", 0.0))))
        adaptive.append((length, float(match.get("score_adaptive", 0.0))))
        for key, value in (components.get("adaptive", {}).get("weights") or {}).items():
            adaptive_weights[key] = adaptive_weights.get(key, 0.0) + value * length
        for key, value in (components.get("fixed", {}).get("weights") or {}).items():
            fixed_weights[key] = fixed_weights.get(key, 0.0) + value * length
    total = sum(length for length, _ in adaptive) or 1
    return {
        "lexical": round(sum(weights["lexical"]) / len(weights["lexical"]), 6) if weights["lexical"] else None,
        "semantic": round(sum(weights["semantic"]) / len(weights["semantic"]), 6) if weights["semantic"] else None,
        "character": round(sum(weights["character"]) / len(weights["character"]), 6) if weights["character"] else None,
        "fixed": round(_weighted(fixed), 6),
        "adaptive": round(_weighted(adaptive), 6),
        "weights": {
            "fixed": {key: round(value / total, 6) for key, value in fixed_weights.items()},
            "adaptive": {key: round(value / total, 6) for key, value in adaptive_weights.items()},
        },
    }


def _weighted(values: Sequence[tuple[int, float]]) -> float:
    total = sum(weight for weight, _ in values)
    if not total:
        return 0.0
    return sum(weight * value for weight, value in values) / total


def _age_seconds(timestamp: str | None) -> float | None:
    if not timestamp:
        return None
    try:
        parsed = datetime.fromisoformat(timestamp)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - parsed).total_seconds()
    except ValueError:
        return None



