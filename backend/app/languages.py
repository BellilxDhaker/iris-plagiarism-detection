"""Language handling for the three supported research languages."""

from __future__ import annotations

import re
import unicodedata

SUPPORTED_LANGUAGES = ("en", "fr", "ar")

LANGUAGE_NAMES = {
    "en": "English",
    "fr": "French",
    "ar": "Arabic",
}

_FRENCH_HINTS = {
    "le",
    "la",
    "les",
    "des",
    "une",
    "dans",
    "avec",
    "pour",
    "est",
    "que",
    "qui",
    "pas",
    "sur",
    "par",
    "plus",
    "mais",
    "comme",
    "sont",
    "cette",
    "leur",
    "nous",
    "vous",
}

_ENGLISH_HINTS = {
    "the",
    "and",
    "of",
    "to",
    "in",
    "is",
    "that",
    "for",
    "with",
    "this",
    "are",
    "was",
    "not",
    "but",
    "from",
    "they",
    "have",
    "which",
}

_ARABIC_RANGE = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")


def normalize_language(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().lower()
    if not cleaned or cleaned in {"auto", "detect"}:
        return None
    mapping = {
        "en": "en",
        "eng": "en",
        "english": "en",
        "fr": "fr",
        "fra": "fr",
        "fre": "fr",
        "french": "fr",
        "ar": "ar",
        "ara": "ar",
        "arabic": "ar",
    }
    if cleaned in mapping:
        return mapping[cleaned]
    if len(cleaned) > 2 and cleaned[:2] in mapping:
        return mapping[cleaned[:2]]
    return None


def language_name(code: str | None) -> str:
    if not code:
        return "Unknown"
    return LANGUAGE_NAMES.get(code, code)


def detect_language(text: str) -> str:
    """Detect the primary language of a text.

    ``langdetect`` is used when installed.  The deterministic Unicode /
    stop-word heuristic is a fallback for minimal environments and keeps the
    pipeline runnable on CPU without optional downloads.
    """

    sample = text[:8000]
    if _ARABIC_RANGE.search(sample):
        arabic_chars = len(_ARABIC_RANGE.findall(sample))
        if arabic_chars >= max(5, len(sample) * 0.01):
            return "ar"

    try:  # pragma: no cover - depends on optional package
        from langdetect import DetectorFactory, detect  # type: ignore

        DetectorFactory.seed = 0
        detected = detect(sample)
        if detected.startswith("ar"):
            return "ar"
        if detected.startswith("fr"):
            return "fr"
        if detected.startswith("en"):
            return "en"
    except Exception:
        pass

    words = re.findall(r"[A-Za-zÀ-ÿ']+", sample.lower())
    french = sum(1 for word in words if word in _FRENCH_HINTS)
    english = sum(1 for word in words if word in _ENGLISH_HINTS)
    if french > english:
        return "fr"
    if english > 0:
        return "en"
    if any(ord(char) > 0x00C0 for char in sample):
        return "fr"
    return "en"


def guess_language_pair(language_a: str | None, language_b: str | None) -> str:
    a = language_a or "unknown"
    b = language_b or "unknown"
    return f"{a}-{b}"


def is_cross_lingual(language_a: str | None, language_b: str | None) -> bool:
    return bool(language_a and language_b and language_a != language_b)


def strip_combining(text: str) -> str:
    return "".join(char for char in text if not unicodedata.combining(char))
