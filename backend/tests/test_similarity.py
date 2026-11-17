import pytest

from backend.app.similarity.fusion import (
    AdaptiveFusionConfig,
    FusionError,
    adaptive_fusion,
    fixed_fusion,
    normalize_weights,
)
from backend.app.similarity.lexical import compare_lexical, tokenize
from backend.app.similarity.sequence import compare_sequence


def test_lexical_identical_text_scores_high():
    text = "Adaptive multilingual plagiarism detection compares passages for human review."
    result = compare_lexical(text, text, "en", "en")
    assert result.score > 0.95
    assert result.tfidf_cosine > 0.95
    assert result.jaccard == pytest.approx(1.0)
    assert result.overlap == pytest.approx(1.0)
    assert result.matched_terms


def test_lexical_unrelated_text_scores_low():
    left = "Machine learning models compare multilingual passages."
    right = "Bread requires flour, water, yeast, and a warm oven."
    result = compare_lexical(left, right, "en", "en")
    assert result.score < 0.2


def test_sequence_detects_verbatim_span_and_punctuation_noise():
    left = "The committee reviewed the submitted manuscript carefully."
    right = "The committee reviewed the submitted manuscript carefully!!"
    result = compare_sequence(left, right)
    assert result.score > 0.9
    assert result.matched_blocks

    unrelated = compare_sequence(left, "A completely different topic about marine biology.")
    assert unrelated.score < result.score


def test_fixed_fusion_uses_configured_weights():
    result = fixed_fusion({"lexical": 1.0, "semantic": 0.0, "character": 0.0})
    assert result.score == pytest.approx(0.30, abs=1e-6)
    assert result.weights == pytest.approx({"lexical": 0.30, "semantic": 0.55, "character": 0.15})


def test_fixed_fusion_renormalizes_missing_semantic_component():
    result = fixed_fusion({"lexical": 0.5, "semantic": None, "character": 0.5})
    assert result.missing_components == ["semantic"]
    assert result.weights["lexical"] == pytest.approx(0.30 / 0.45)
    assert result.weights["character"] == pytest.approx(0.15 / 0.45)
    assert "renormalised" in " ".join(result.reasons).lower()


def test_fusion_requires_at_least_one_component():
    with pytest.raises(FusionError):
        fixed_fusion({"lexical": None, "semantic": None, "character": None})
    with pytest.raises(FusionError):
        adaptive_fusion({"lexical": None, "semantic": None, "character": None})


def test_adaptive_fusion_boosts_semantic_for_cross_lingual_pairs():
    components = {"lexical": 0.2, "semantic": 0.85, "character": 0.1}
    monolingual = adaptive_fusion(components, {"cross_lingual": False})
    cross_lingual = adaptive_fusion(components, {"cross_lingual": True})
    assert cross_lingual.weights["semantic"] > monolingual.weights["semantic"]
    assert cross_lingual.score >= monolingual.score
    assert cross_lingual.reasons


def test_adaptive_config_is_configurable():
    config = AdaptiveFusionConfig(temperature=0.5)
    result = adaptive_fusion(
        {"lexical": 0.7, "semantic": 0.3, "character": 0.2},
        {"average_chars": 900},
        config,
    )
    assert set(result.weights) == {"lexical", "semantic", "character"}
    assert sum(result.weights.values()) == pytest.approx(1.0)


def test_normalize_weights_handles_zero_total():
    weights = normalize_weights({"lexical": 0.0, "semantic": 0.0})
    assert weights == pytest.approx({"lexical": 0.5, "semantic": 0.5})


def test_tokenize_removes_stopwords_per_language():
    assert "the" not in tokenize("the study of the model", "en", remove_stopwords=True)
    assert "le" not in tokenize("le modèle de la recherche", "fr", remove_stopwords=True)
