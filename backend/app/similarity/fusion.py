"""Fixed and adaptive hybrid similarity fusion.

Fixed baseline
--------------
``S_fixed = a * L + b * E + g * C`` with default ``(0.30, 0.55, 0.15)``.
Missing components (for example a failed semantic encoder) are excluded and the
remaining weights are renormalised; no component score is ever invented.

Adaptive fusion
---------------
A feature-conditioned softmax gate estimates interpretable component weights:

    z_k = theta_k . x
    w_k = exp(z_k) / sum_j exp(z_j)          (over available components)
    S_adaptive = sum_k w_k * c_k

where ``x`` contains the component scores themselves plus comparison context
(cross-lingual flag, component agreement, lexical overlap, passage length).  The
``theta`` coefficients below are a transparent, configurable prior.  They are
*not* claimed to be scientifically optimal; they must be tuned on a validation
split before any test-set evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

COMPONENTS = ("lexical", "semantic", "character")

DEFAULT_FIXED_WEIGHTS = (0.30, 0.55, 0.15)

# theta_k vectors. Feature order is documented in FEATURES.
FEATURES = (
    "bias",
    "lexical",
    "semantic",
    "character",
    "cross",
    "agreement",
    "overlap",
    "length",
    "semantic_available",
)

DEFAULT_ADAPTIVE_COEFFICIENTS: dict[str, dict[str, float]] = {
    "lexical": {
        "bias": math.log(0.30),
        "lexical": 1.20,
        "cross": -1.40,
        "agreement": 0.20,
        "overlap": 0.40,
    },
    "semantic": {
        "bias": math.log(0.55),
        "semantic": 1.20,
        "cross": 1.50,
        "agreement": 0.60,
        "overlap": 0.20,
    },
    "character": {
        "bias": math.log(0.15),
        "character": 1.20,
        "cross": -1.00,
        "agreement": 0.80,
    },
}


class FusionError(ValueError):
    """Raised when no component score is available for fusion."""


@dataclass
class AdaptiveFusionConfig:
    coefficients: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            component: dict(values)
            for component, values in DEFAULT_ADAPTIVE_COEFFICIENTS.items()
        }
    )
    temperature: float = 1.0

    def as_dict(self) -> dict:
        return {
            "coefficients": self.coefficients,
            "temperature": self.temperature,
        }


@dataclass
class FusionResult:
    score: float
    weights: dict[str, float]
    method: str
    features: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    missing_components: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "score": round(self.score, 6),
            "weights": {key: round(value, 6) for key, value in self.weights.items()},
            "method": self.method,
            "features": {key: round(value, 6) for key, value in self.features.items()},
            "reasons": self.reasons,
            "missing_components": self.missing_components,
        }


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def normalize_weights(weights: Mapping[str, float]) -> dict[str, float]:
    cleaned = {key: max(0.0, float(value)) for key, value in weights.items()}
    total = sum(cleaned.values())
    if total <= 0:
        share = 1.0 / len(cleaned) if cleaned else 0.0
        return {key: share for key in cleaned}
    return {key: value / total for key, value in cleaned.items()}


def _available_components(components: Mapping[str, float | None]) -> dict[str, float]:
    return {
        component: _clip(components[component])
        for component in COMPONENTS
        if components.get(component) is not None
    }


def fixed_fusion(
    components: Mapping[str, float | None],
    weights: tuple[float, float, float] | None = None,
) -> FusionResult:
    weights = weights or DEFAULT_FIXED_WEIGHTS
    if len(weights) != 3:
        raise ValueError("Fixed fusion expects three weights (lexical, semantic, character).")
    configured = dict(zip(COMPONENTS, weights))
    available = _available_components(components)
    if not available:
        raise FusionError("No similarity component is available for fusion.")

    active = {component: configured[component] for component in available}
    normalized = normalize_weights(active)
    score = sum(normalized[component] * available[component] for component in normalized)
    missing = [component for component in COMPONENTS if component not in available]
    reasons = [
        "Fixed baseline uses configured weights "
        f"lexical={configured['lexical']:.2f}, semantic={configured['semantic']:.2f}, "
        f"character={configured['character']:.2f}."
    ]
    if missing:
        reasons.append(
            "Missing components excluded and remaining weights renormalised: "
            + ", ".join(missing)
            + "."
        )
    return FusionResult(
        score=_clip(score),
        weights=normalized,
        method="fixed",
        features={},
        reasons=reasons,
        missing_components=missing,
    )


def _feature_vector(
    available: Mapping[str, float],
    context: Mapping[str, float | bool | None],
) -> dict[str, float]:
    scores = list(available.values())
    mean = sum(scores) / len(scores)
    variance = sum((value - mean) ** 2 for value in scores) / len(scores)
    agreement = _clip(1.0 - math.sqrt(variance))
    cross = 1.0 if context.get("cross_lingual") else 0.0
    overlap = _clip(float(context.get("lexical_overlap") or 0.0))
    average_chars = float(context.get("average_chars") or 0.0)
    length = _clip(math.log1p(max(0.0, average_chars)) / 8.0)
    return {
        "bias": 1.0,
        "lexical": available.get("lexical", 0.0),
        "semantic": available.get("semantic", 0.0),
        "character": available.get("character", 0.0),
        "cross": cross,
        "agreement": agreement,
        "overlap": overlap,
        "length": length,
        "semantic_available": 1.0 if "semantic" in available else 0.0,
    }


def adaptive_fusion(
    components: Mapping[str, float | None],
    context: Mapping[str, float | bool | None] | None = None,
    config: AdaptiveFusionConfig | None = None,
) -> FusionResult:
    config = config or AdaptiveFusionConfig()
    context = context or {}
    available = _available_components(components)
    if not available:
        raise FusionError("No similarity component is available for adaptive fusion.")

    features = _feature_vector(available, context)
    logits: dict[str, float] = {}
    for component in COMPONENTS:
        if component not in available:
            continue
        coefficients = config.coefficients.get(component, {})
        logits[component] = sum(
            float(coefficients.get(feature, 0.0)) * features[feature] for feature in FEATURES
        ) / max(config.temperature, 1e-6)

    maximum = max(logits.values())
    exponentials = {component: math.exp(value - maximum) for component, value in logits.items()}
    total = sum(exponentials.values())
    weights = {component: value / total for component, value in exponentials.items()}
    score = sum(weights[component] * available[component] for component in weights)
    weights = normalize_weights({component: weights.get(component, 0.0) for component in COMPONENTS})

    dominant = max(weights, key=weights.get)
    reasons = [
        f"Dominant component: {dominant} (weight {weights[dominant]:.3f}).",
        f"Component agreement={features['agreement']:.3f}, "
        f"lexical overlap={features['overlap']:.3f}, length={features['length']:.3f}.",
    ]
    if context.get("cross_lingual"):
        reasons.append("Cross-lingual pair detected: semantic weight boosted, lexical/character reduced.")
    missing = [component for component in COMPONENTS if component not in available]
    if missing:
        reasons.append("Unavailable components excluded from the softmax gate: " + ", ".join(missing) + ".")

    return FusionResult(
        score=_clip(score),
        weights=weights,
        method="adaptive",
        features=features,
        reasons=reasons,
        missing_components=missing,
    )
