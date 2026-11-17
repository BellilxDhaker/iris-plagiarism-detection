"""Pydantic request/response schemas for the public API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    database: str
    embedding_backend: str
    embedding_model: str
    search_provider: str
    web_search_configured: bool


class DocumentUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=300)
    language: Literal["en", "fr", "ar"] | None = None


class AnalysisOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    passage_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k_candidates: int | None = Field(default=None, ge=1, le=200)
    chunk_target_chars: int | None = Field(default=None, ge=50, le=20_000)
    chunk_overlap_chars: int | None = Field(default=None, ge=0, le=10_000)
    chunk_min_chars: int | None = Field(default=None, ge=10, le=10_000)
    chunk_max_chars: int | None = Field(default=None, ge=50, le=50_000)

    @field_validator("chunk_max_chars")
    @classmethod
    def _reasonable_max(cls, value: int | None) -> int | None:
        if value is not None and value < 50:
            raise ValueError("chunk_max_chars must be at least 50")
        return value


class ResearchExperimentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    dataset_path: str | None = Field(
        default=None,
        description="Path to a JSONL dataset inside the configured datasets directory.",
    )
    seed: int = Field(default=13, ge=0)
    validation_ratio: float = Field(default=0.2, gt=0.0, lt=0.5)
    test_ratio: float = Field(default=0.2, gt=0.0, lt=0.5)
    run_scenarios: bool = True
    run_ablation: bool = True


class ProgressResponse(BaseModel):
    id: str
    status: str
    progress: int
    message: str | None = None
    error: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None


class MatchResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str | None = None
    result_id: str | None = None
    submitted_start: int
    submitted_end: int
    submitted_text: str
    source_start: int
    source_end: int
    source_text: str
    source_page: int | None = None
    language_a: str | None = None
    language_b: str | None = None
    score_fixed: float
    score_adaptive: float
    components: dict[str, Any] = Field(default_factory=dict)


class AnalysisResultResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str | None = None
    source_type: str
    source_document_id: str | None = None
    source_url: str | None = None
    source_title: str | None = None
    source_language: str | None = None
    score_fixed: float
    score_adaptive: float
    coverage: float = 0.0
    match_count: int = 0
    components: dict[str, Any] = Field(default_factory=dict)
    matches: list[MatchResponse] = Field(default_factory=list)


class AnalysisDetailResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    document_id: str | None = None
    filename: str | None = None
    mode: str
    requested_language: str | None = None
    language: str | None = None
    status: str
    progress: int
    message: str | None = None
    error: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    stats: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    results: list[AnalysisResultResponse] = Field(default_factory=list)


class PaginatedResponse(BaseModel):
    items: list[Any]
    total: int
    limit: int
    offset: int


class ErrorResponse(BaseModel):
    detail: str
