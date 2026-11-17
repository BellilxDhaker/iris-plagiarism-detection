"""Independent similarity components and hybrid fusion."""

from .fusion import (  # noqa: F401
    AdaptiveFusionConfig,
    FusionResult,
    adaptive_fusion,
    fixed_fusion,
    normalize_weights,
)
from .lexical import LexicalResult, compare_lexical, tokenize  # noqa: F401
from .semantic import SemanticResult, compare_semantic  # noqa: F401
from .sequence import SequenceResult, compare_sequence  # noqa: F401

__all__ = [
    "AdaptiveFusionConfig",
    "FusionResult",
    "LexicalResult",
    "SemanticResult",
    "SequenceResult",
    "adaptive_fusion",
    "compare_lexical",
    "compare_semantic",
    "compare_sequence",
    "fixed_fusion",
    "normalize_weights",
    "tokenize",
]
