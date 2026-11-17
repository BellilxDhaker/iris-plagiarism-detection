"""Passage-pair scoring and evidence merging."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .config import Settings, get_settings
from .languages import guess_language_pair, is_cross_lingual
from .similarity.fusion import (
    AdaptiveFusionConfig,
    FusionError,
    FusionResult,
    adaptive_fusion,
    fixed_fusion,
)
from .similarity.lexical import compare_lexical
from .similarity.semantic import compare_semantic
from .similarity.sequence import compare_sequence


@dataclass
class PairScore:
    lexical: dict[str, Any]
    sequence: dict[str, Any]
    semantic: dict[str, Any]
    fixed: dict[str, Any]
    adaptive: dict[str, Any]
    language_pair: str
    cross_lingual: bool
    processing_ms: float

    @property
    def components(self) -> dict[str, float | None]:
        return {
            "lexical": self.lexical.get("score"),
            "semantic": self.semantic.get("score"),
            "character": self.sequence.get("score"),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "components": self.components,
            "lexical": self.lexical,
            "sequence": self.sequence,
            "semantic": self.semantic,
            "fixed": self.fixed,
            "adaptive": self.adaptive,
            "language_pair": self.language_pair,
            "cross_lingual": self.cross_lingual,
            "processing_ms": round(self.processing_ms, 4),
        }


def score_pair(
    text_a: str,
    text_b: str,
    language_a: str | None,
    language_b: str | None,
    provider,
    *,
    settings: Settings | None = None,
    vector_a: np.ndarray | None = None,
    vector_b: np.ndarray | None = None,
    adaptive_config: AdaptiveFusionConfig | None = None,
) -> PairScore:
    settings = settings or get_settings()
    started = time.perf_counter()
    lexical = compare_lexical(text_a, text_b, language_a, language_b)
    sequence = compare_sequence(text_a, text_b)
    semantic = compare_semantic(
        text_a, text_b, provider, vector_a=vector_a, vector_b=vector_b
    )

    components = {
        "lexical": lexical.score,
        "semantic": semantic.score,
        "character": sequence.score,
    }
    cross = is_cross_lingual(language_a, language_b)
    context = {
        "cross_lingual": cross,
        "lexical_overlap": lexical.overlap,
        "average_chars": (len(text_a) + len(text_b)) / 2.0,
    }
    try:
        fixed = fixed_fusion(components, settings.fixed_weights)
    except FusionError:
        fixed = FusionResult(0.0, {}, "fixed", reasons=["No component available."])
    try:
        adaptive = adaptive_fusion(components, context, adaptive_config)
    except FusionError:
        adaptive = FusionResult(0.0, {}, "adaptive", reasons=["No component available."])

    return PairScore(
        lexical=lexical.as_dict(),
        sequence=sequence.as_dict(),
        semantic=semantic.as_dict(),
        fixed=fixed.as_dict(),
        adaptive=adaptive.as_dict(),
        language_pair=guess_language_pair(language_a, language_b),
        cross_lingual=cross,
        processing_ms=(time.perf_counter() - started) * 1000.0,
    )


def merge_span_matches(
    matches: Sequence[Mapping[str, Any]],
    original_text: str,
    *,
    max_gap: int = 0,
) -> list[dict[str, Any]]:
    """Merge overlapping submitted ranges from one source without losing the
    strongest evidence for the merged region."""

    if not matches:
        return []
    ordered = sorted(matches, key=lambda item: (item["submitted_start"], item["submitted_end"]))
    merged: list[dict[str, Any]] = []
    for match in ordered:
        candidate = dict(match)
        if not merged:
            merged.append(candidate)
            continue
        current = merged[-1]
        if candidate["submitted_start"] <= current["submitted_end"] + max_gap:
            best = max(current, candidate, key=lambda item: item.get("score_adaptive", 0.0))
            start = min(current["submitted_start"], candidate["submitted_start"])
            end = max(current["submitted_end"], candidate["submitted_end"])
            merged_region = dict(best)
            merged_region["submitted_start"] = start
            merged_region["submitted_end"] = max(start, end)
            merged_region["submitted_text"] = original_text[start:end]
            merged_region["merged_count"] = int(current.get("merged_count", 1)) + 1
            merged[-1] = merged_region
        else:
            merged.append(candidate)
    return merged


def union_length(spans: Sequence[tuple[int, int]]) -> int:
    if not spans:
        return 0
    ordered = sorted(spans)
    total = 0
    current_start, current_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += max(0, current_end - current_start)
            current_start, current_end = start, end
    total += max(0, current_end - current_start)
    return total


def coverage(matches: Sequence[Mapping[str, Any]], total_length: int) -> float:
    if total_length <= 0:
        return 0.0
    span_length = union_length(
        [
            (int(match["submitted_start"]), int(match["submitted_end"]))
            for match in matches
            if match["submitted_end"] > match["submitted_start"]
        ]
    )
    return max(0.0, min(1.0, span_length / total_length))


def weighted_match_score(matches: Sequence[Mapping[str, Any]]) -> float:
    total_weight = 0
    weighted = 0.0
    for match in matches:
        weight = max(1, int(match["submitted_end"]) - int(match["submitted_start"]))
        weighted += weight * float(match.get("score_adaptive", 0.0))
        total_weight += weight
    return weighted / total_weight if total_weight else 0.0


def document_similarity(source_matches: Mapping[str, Sequence[Mapping[str, Any]]], total_length: int) -> dict[str, Any]:
    """Document-level signal from coverage-weighted source evidence.

    Combined across independent sources with a noisy-OR so that identifying a
    second source adds evidence without double counting identical passages.
    """

    if total_length <= 0:
        return {"similarity": 0.0, "coverage": 0.0, "sources": 0.0}
    signals: list[float] = []
    coverages: list[float] = []
    for matches in source_matches.values():
        if not matches:
            continue
        source_coverage = coverage(matches, total_length)
        confidence = weighted_match_score(matches)
        signals.append(max(0.0, min(1.0, source_coverage * confidence)))
        coverages.append(source_coverage)
    if not signals:
        return {"similarity": 0.0, "coverage": 0.0, "sources": 0.0}
    combined = 1.0 - math.prod(1.0 - signal for signal in signals)
    return {
        "similarity": max(0.0, min(1.0, combined)),
        "coverage": max(coverages),
        "sources": float(len(signals)),
    }
