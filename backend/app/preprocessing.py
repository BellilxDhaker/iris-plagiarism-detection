"""Language-aware normalization and segmentation.

Normalization never mutates the stored original text.  It produces a parallel
normalized string plus a character map so every normalized offset can be mapped
back to the original document for accurate highlighting.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_SENTENCE_BOUNDARY_RE = re.compile(r"\n+|[.!?؟۔…]+(?=\s|$)")

_ARABIC_DIACRITICS = set(range(0x064B, 0x0660)) | {0x0670, 0x06D6, 0x06D7, 0x06D8, 0x06D9, 0x06DA, 0x06DB, 0x06DC, 0x06DD, 0x06DE, 0x06DF, 0x06E0, 0x06E1, 0x06E2, 0x06E3, 0x06E4, 0x06E7, 0x06E8, 0x06EA, 0x06EB, 0x06EC, 0x06ED}
_ARABIC_LETTER_MAP = {
    "\u0623": "\u0627",  # أ -> ا
    "\u0625": "\u0627",  # إ -> ا
    "\u0622": "\u0627",  # آ -> ا
    "\u0671": "\u0627",  # ٱ -> ا
    "\u0649": "\u064a",  # ى -> ي
    "\u0626": "\u064a",  # ئ -> ي
    "\u0624": "\u0648",  # ؤ -> و
    "\u0629": "\u0647",  # ة -> ه
}
_PUNCTUATION_MAP = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201b": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u00a0": " ",
    "\u200b": "",
    "\ufeff": "",
}
_ARABIC_DIGITS = {chr(0x0660 + index): str(index) for index in range(10)}
_ARABIC_DIGITS.update({chr(0x06F0 + index): str(index) for index in range(10)})


@dataclass(frozen=True)
class NormalizedText:
    text: str
    char_map: tuple[int, ...]
    original_length: int
    language: str | None

    def original_span(self, start: int, end: int) -> tuple[int, int]:
        """Map a normalized ``[start, end)`` span to original offsets."""

        if not self.char_map:
            return (0, 0)
        start = max(0, min(start, len(self.char_map)))
        end = max(start, min(end, len(self.char_map)))
        if start == end:
            position = self.char_map[min(start, len(self.char_map) - 1)]
            return (position, position)
        original_start = self.char_map[start]
        original_end = self.char_map[end - 1] + 1
        return (original_start, min(original_end, self.original_length))


@dataclass(frozen=True)
class SentenceSpan:
    start: int
    end: int


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    ordinal: int
    text: str
    normalized_text: str
    start_offset: int
    end_offset: int
    page: int | None
    language: str | None
    token_count: int


@dataclass(frozen=True)
class SegmentationConfig:
    target_chars: int = 900
    overlap_chars: int = 150
    min_chars: int = 120
    max_chars: int = 1800


def _normalize_character(char: str, language: str | None, strip_arabic_diacritics: bool) -> str:
    if char in _PUNCTUATION_MAP:
        return _PUNCTUATION_MAP[char]
    if char in _ARABIC_DIGITS:
        return _ARABIC_DIGITS[char]

    normalized = unicodedata.normalize("NFKC", char)
    output: list[str] = []
    for current in normalized:
        code = ord(current)
        if language == "ar" or _is_arabic(code):
            if strip_arabic_diacritics and (code in _ARABIC_DIACRITICS or unicodedata.combining(current)):
                continue
            if code == 0x0640:  # tatweel
                continue
            current = _ARABIC_LETTER_MAP.get(current, current)
        elif language in {"en", "fr", None} and current.isalpha():
            current = current.lower()
        output.append(current)
    return "".join(output)


def _is_arabic(code: int) -> bool:
    return 0x0600 <= code <= 0x08FF


def normalize_text(
    text: str,
    language: str | None = None,
    *,
    strip_arabic_diacritics: bool = True,
    lowercase_latin: bool = True,
) -> NormalizedText:
    """Return a normalized string plus a per-character offset map."""

    output: list[str] = []
    mapping: list[int] = []
    pending_space = False
    space_index = 0

    for index, char in enumerate(text):
        if char.isspace():
            if output and not pending_space:
                pending_space = True
                space_index = index
            continue

        normalized = _normalize_character(char, language, strip_arabic_diacritics)
        if not normalized:
            continue
        if language not in {"ar"} and not lowercase_latin:
            # Caller explicitly requested case preservation.
            normalized = unicodedata.normalize("NFKC", char)
            normalized = _PUNCTUATION_MAP.get(char, normalized)

        if pending_space:
            output.append(" ")
            mapping.append(space_index)
            pending_space = False

        for produced in normalized:
            output.append(produced)
            mapping.append(index)

    return NormalizedText(
        text="".join(output),
        char_map=tuple(mapping),
        original_length=len(text),
        language=language,
    )


def split_sentences(normalized: NormalizedText) -> list[SentenceSpan]:
    text = normalized.text
    spans: list[SentenceSpan] = []
    cursor = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(text):
        end = match.end()
        if end <= cursor:
            continue
        span = _trim_span(text, cursor, end)
        if span:
            spans.append(span)
        cursor = end
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
    tail = _trim_span(text, cursor, len(text))
    if tail:
        spans.append(tail)
    if not spans and text.strip():
        span = _trim_span(text, 0, len(text))
        if span:
            spans.append(span)
    return spans


def _trim_span(text: str, start: int, end: int) -> SentenceSpan | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return SentenceSpan(start, end)


def token_count(text: str) -> int:
    return len(_TOKEN_RE.findall(text))


def _hard_split(
    text: str,
    normalized: NormalizedText,
    start: int,
    end: int,
    config: SegmentationConfig,
) -> Iterable[tuple[int, int]]:
    step = max(1, config.max_chars - config.overlap_chars)
    position = start
    while position < end:
        window_end = min(end, position + config.max_chars)
        yield position, window_end
        if window_end >= end:
            break
        position += step


def segment_document(
    original_text: str,
    normalized: NormalizedText,
    document_id: str,
    language: str | None,
    config: SegmentationConfig | None = None,
    page_for_offset: Callable[[int], int | None] | None = None,
) -> list[Chunk]:
    """Segment a document into overlapping, offset-preserving chunks."""

    config = config or SegmentationConfig()
    sentences = split_sentences(normalized)
    if not sentences:
        return []

    normalized_spans: list[tuple[int, int]] = []
    index = 0
    while index < len(sentences):
        block_start = index
        total = 0
        block_end = index
        while block_end < len(sentences):
            length = sentences[block_end].end - sentences[block_end].start
            if block_end > block_start and total + length > config.target_chars:
                break
            total += length
            block_end += 1
            if total >= config.max_chars:
                break

        span_start = sentences[block_start].start
        span_end = sentences[block_end - 1].end

        if span_end - span_start > config.max_chars:
            normalized_spans.extend(_hard_split(normalized.text, normalized, span_start, span_end, config))
        else:
            normalized_spans.append((span_start, span_end))

        if block_end >= len(sentences):
            break

        next_index = block_end
        trailing = 0
        while next_index - 1 > block_start:
            candidate = sentences[next_index - 1]
            length = candidate.end - candidate.start
            if trailing + length > config.overlap_chars:
                break
            trailing += length
            next_index -= 1
        index = next_index if next_index > block_start else block_end
        if index <= block_start:
            index = block_end

    chunks: list[Chunk] = []
    for ordinal, (norm_start, norm_end) in enumerate(normalized_spans):
        original_start, original_end = normalized.original_span(norm_start, norm_end)
        if original_end <= original_start:
            continue
        chunk_text = original_text[original_start:original_end]
        chunk_normalized = normalized.text[norm_start:norm_end].strip()
        if not chunk_normalized:
            continue
        page = page_for_offset(original_start) if page_for_offset else None
        chunks.append(
            Chunk(
                id=f"{document_id}:{ordinal}",
                document_id=document_id,
                ordinal=ordinal,
                text=chunk_text,
                normalized_text=chunk_normalized,
                start_offset=original_start,
                end_offset=original_end,
                page=page,
                language=language,
                token_count=token_count(chunk_normalized),
            )
        )

    if not chunks and original_text.strip():
        _, original_end = normalized.original_span(0, len(normalized.text))
        chunks.append(
            Chunk(
                id=f"{document_id}:0",
                document_id=document_id,
                ordinal=0,
                text=original_text,
                normalized_text=normalized.text.strip(),
                start_offset=0,
                end_offset=max(original_end, len(original_text)),
                page=page_for_offset(0) if page_for_offset else None,
                language=language,
                token_count=token_count(normalized.text),
            )
        )
    return chunks


def language_from_chunks(chunks: Sequence[Chunk]) -> str | None:
    for chunk in chunks:
        if chunk.language:
            return chunk.language
    return None
