"""Lexical similarity: TF-IDF cosine, word overlap, Jaccard and matched terms."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

STOPWORDS: dict[str, set[str]] = {
    "en": {
        "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
        "from", "had", "has", "have", "he", "her", "his", "i", "if", "in", "is",
        "it", "its", "not", "of", "on", "or", "our", "she", "so", "that", "the",
        "their", "them", "then", "there", "these", "they", "this", "to", "was",
        "we", "were", "which", "who", "will", "with", "you", "your", "would",
        "can", "could", "should", "may", "might", "do", "does", "did", "than",
        "also", "into", "such", "more", "most", "some", "any", "all", "each",
    },
    "fr": {
        "le", "la", "les", "un", "une", "des", "du", "de", "et", "ou", "en",
        "dans", "sur", "sous", "avec", "pour", "par", "pas", "ne", "que", "qui",
        "quoi", "dont", "où", "ce", "cet", "cette", "ces", "son", "sa", "ses",
        "leur", "leurs", "nous", "vous", "ils", "elles", "je", "tu", "il", "elle",
        "on", "est", "sont", "été", "être", "avoir", "a", "ont", "au", "aux",
        "comme", "plus", "moins", "mais", "donc", "car", "si", "aussi", "tout",
        "tous", "toute", "toutes", "cette", "l", "d", "s", "n", "y",
    },
    "ar": {
        "في", "من", "على", "إلى", "الى", "عن", "أن", "ان", "إن", "اذا", "إذا",
        "التي", "الذي", "الذين", "هو", "هي", "هم", "هن", "هذا", "هذه", "ذلك",
        "تلك", "هؤلاء", "كان", "كانت", "يكون", "تكون", "مع", "أو", "او", "ثم",
        "لا", "لم", "لن", "ما", "ماذا", "كل", "بعض", "بين", "قد", "كما", "هناك",
        "و", "ف", "ب", "ل", "ك", "ال", "وال", "بال", "لل", "عند", "حتى", "بعد",
        "قبل", "دون", "غير", "أي", "اي", "أيضا", "أيضاً", "ايضا",
    },
}

_LENGTH_WEIGHT = {"en": 1.0, "fr": 1.0, "ar": 1.0}


def tokenize(text: str, language: str | None = None, *, remove_stopwords: bool = False) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        stop = STOPWORDS.get(language or "", set())
        filtered = [token for token in tokens if token not in stop and len(token) > 1]
        if filtered:
            return filtered
    return tokens


@dataclass
class LexicalResult:
    score: float
    tfidf_cosine: float
    jaccard: float
    overlap: float
    matched_terms: list[str] = field(default_factory=list)
    token_count_a: int = 0
    token_count_b: int = 0
    backend: str = "tfidf-word-cosine"

    def as_dict(self) -> dict:
        return {
            "score": round(self.score, 6),
            "tfidf_cosine": round(self.tfidf_cosine, 6),
            "jaccard": round(self.jaccard, 6),
            "overlap": round(self.overlap, 6),
            "matched_terms": self.matched_terms,
            "token_count_a": self.token_count_a,
            "token_count_b": self.token_count_b,
            "backend": self.backend,
        }


def _tfidf_cosine(tokens_a: list[str], tokens_b: list[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vectorizer = TfidfVectorizer(
            analyzer=lambda tokens: list(tokens),
            lowercase=False,
            token_pattern=None,
        )
        matrix = vectorizer.fit_transform([tokens_a, tokens_b])
        return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    except Exception:
        # Deterministic fallback keeps the component functional if scikit-learn
        # is unavailable; the backend label records the fallback.
        return _manual_tfidf_cosine(tokens_a, tokens_b)


def _manual_tfidf_cosine(tokens_a: list[str], tokens_b: list[str]) -> float:
    counts_a = Counter(tokens_a)
    counts_b = Counter(tokens_b)
    vocabulary = set(counts_a) | set(counts_b)
    if not vocabulary:
        return 0.0
    df = {term: (1 if term in counts_a else 0) + (1 if term in counts_b else 0) for term in vocabulary}
    idf = {term: np.log((1 + 2) / (1 + df[term])) + 1 for term in vocabulary}
    vec_a = np.array([counts_a.get(term, 0) * idf[term] for term in sorted(vocabulary)])
    vec_b = np.array([counts_b.get(term, 0) * idf[term] for term in sorted(vocabulary)])
    denominator = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    return float(np.dot(vec_a, vec_b) / denominator) if denominator else 0.0


def compare_lexical(
    text_a: str,
    text_b: str,
    language_a: str | None = None,
    language_b: str | None = None,
    *,
    use_stopwords: bool = True,
) -> LexicalResult:
    tokens_a = tokenize(text_a, language_a, remove_stopwords=use_stopwords)
    tokens_b = tokenize(text_b, language_b, remove_stopwords=use_stopwords)
    if not tokens_a or not tokens_b:
        return LexicalResult(
            score=0.0,
            tfidf_cosine=0.0,
            jaccard=0.0,
            overlap=0.0,
            token_count_a=len(tokens_a),
            token_count_b=len(tokens_b),
        )

    set_a, set_b = set(tokens_a), set(tokens_b)
    intersection = set_a & set_b
    union = set_a | set_b
    jaccard = len(intersection) / len(union) if union else 0.0
    overlap = len(intersection) / min(len(set_a), len(set_b)) if intersection else 0.0
    tfidf = _tfidf_cosine(tokens_a, tokens_b)

    counts_a = Counter(tokens_a)
    counts_b = Counter(tokens_b)
    ranked = sorted(
        intersection,
        key=lambda term: counts_a[term] + counts_b[term],
        reverse=True,
    )
    matched_terms = ranked[:20]

    backend = "tfidf-word-cosine"
    if not _sklearn_available():
        backend = "manual-tfidf-word-cosine"

    return LexicalResult(
        score=max(0.0, min(1.0, tfidf)),
        tfidf_cosine=tfidf,
        jaccard=jaccard,
        overlap=overlap,
        matched_terms=matched_terms,
        token_count_a=len(tokens_a),
        token_count_b=len(tokens_b),
        backend=backend,
    )


def _sklearn_available() -> bool:
    try:
        import sklearn  # noqa: F401

        return True
    except Exception:
        return False


def bm25_document_tokens(text: str, language: str | None = None) -> Iterable[str]:
    return tokenize(text, language, remove_stopwords=True)
