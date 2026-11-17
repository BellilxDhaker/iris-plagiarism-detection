"""Character and sequence similarity for lightly modified copying."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

_SPACE_RE = re.compile(r"\s+")


def _compact(text: str) -> str:
    return _SPACE_RE.sub(" ", text.lower()).strip()


def _char_ngrams(text: str, size: int = 3) -> set[str]:
    if len(text) < size:
        return {text} if text else set()
    return {text[index : index + size] for index in range(len(text) - size + 1)}


@dataclass
class SequenceResult:
    score: float
    char_ngram_jaccard: float
    sequence_ratio: float
    lcs_ratio: float
    char_overlap: float
    matched_blocks: list[dict] = field(default_factory=list)
    backend: str = "char-3gram+sequencematcher"

    def as_dict(self) -> dict:
        return {
            "score": round(self.score, 6),
            "char_ngram_jaccard": round(self.char_ngram_jaccard, 6),
            "sequence_ratio": round(self.sequence_ratio, 6),
            "lcs_ratio": round(self.lcs_ratio, 6),
            "char_overlap": round(self.char_overlap, 6),
            "matched_blocks": self.matched_blocks,
            "backend": self.backend,
        }


def compare_sequence(text_a: str, text_b: str, *, ngram_size: int = 3) -> SequenceResult:
    a = _compact(text_a)
    b = _compact(text_b)
    if not a or not b:
        return SequenceResult(0.0, 0.0, 0.0, 0.0, 0.0)

    grams_a = _char_ngrams(a, ngram_size)
    grams_b = _char_ngrams(b, ngram_size)
    union = grams_a | grams_b
    char_ngram_jaccard = len(grams_a & grams_b) / len(union) if union else 0.0

    matcher = SequenceMatcher(None, a, b, autojunk=False)
    sequence_ratio = matcher.ratio()
    blocks = [block for block in matcher.get_matching_blocks() if block.size > 0]
    matched_characters = sum(block.size for block in blocks)
    lcs_ratio = matched_characters / max(1, min(len(a), len(b)))
    char_overlap = 2.0 * matched_characters / max(1, len(a) + len(b))

    score = 0.5 * char_ngram_jaccard + 0.5 * sequence_ratio
    matched_blocks = [
        {
            "a_start": block.a,
            "a_end": block.a + block.size,
            "b_start": block.b,
            "b_end": block.b + block.size,
            "size": block.size,
        }
        for block in sorted(blocks, key=lambda block: block.size, reverse=True)[:5]
    ]
    return SequenceResult(
        score=max(0.0, min(1.0, score)),
        char_ngram_jaccard=char_ngram_jaccard,
        sequence_ratio=sequence_ratio,
        lcs_ratio=lcs_ratio,
        char_overlap=char_overlap,
        matched_blocks=matched_blocks,
    )
