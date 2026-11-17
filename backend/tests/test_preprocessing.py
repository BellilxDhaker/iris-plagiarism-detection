import pytest

from backend.app.preprocessing import (
    SegmentationConfig,
    normalize_text,
    segment_document,
    split_sentences,
    token_count,
)


def test_normalization_lowercases_and_collapses_whitespace():
    original = "  Hello,   World!  "
    normalized = normalize_text(original, language="en")
    assert normalized.text == "hello, world!"
    start, end = normalized.original_span(0, 5)
    assert original[start:end] == "Hello"
    assert normalized.original_length == len(original)


def test_arabic_normalization_strips_diacritics_and_maps_letters():
    original = "العَلَمُ أَكَادِيمِيَّة ١٢٣"
    normalized = normalize_text(original, language="ar")
    assert "َ" not in normalized.text
    assert "٣" not in normalized.text
    assert "123" in normalized.text
    assert "اكاديميه" in normalized.text
    assert len(normalized.char_map) == len(normalized.text)


def test_offset_map_covers_every_normalized_character():
    original = "L’étude — café\tdeux"
    normalized = normalize_text(original, language="fr")
    assert normalized.text == "l'étude - café deux"
    assert all(0 <= index < len(original) for index in normalized.char_map)
    start, end = normalized.original_span(0, len(normalized.text))
    assert start == 0
    assert end == len(original)


def test_sentence_split_and_segmentation_preserve_offsets():
    text = (
        "Adaptive similarity compares lexical evidence. "
        "Semantic models handle paraphrase across languages. "
        "Character overlap catches near-verbatim copying. "
        "Human review remains essential for every flagged passage."
    )
    normalized = normalize_text(text, language="en")
    sentences = split_sentences(normalized)
    assert len(sentences) >= 3

    chunks = segment_document(
        text,
        normalized,
        document_id="doc-1",
        language="en",
        config=SegmentationConfig(target_chars=80, overlap_chars=30, min_chars=20, max_chars=200),
    )
    assert chunks
    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.token_count > 0
        assert text[chunk.start_offset:chunk.end_offset] == chunk.text
        assert chunk.normalized_text
        assert chunk.id.startswith("doc-1:")


def test_token_count_handles_unicode_words():
    assert token_count("Un deux trois") == 3
    assert token_count("مرحبا بالعالم") == 2
    assert token_count("") == 0
