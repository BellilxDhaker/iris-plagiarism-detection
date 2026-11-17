"""FastAPI routes for documents, analyses, research, and health."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

from . import database as db
from .config import get_settings
from .documents import DocumentError, ingest_document, validate_upload
from .embeddings import get_embedding_provider
from .languages import normalize_language
from .pipeline import run_analysis_job
from .schemas import (
    AnalysisDetailResponse,
    AnalysisOptions,
    DocumentUpdate,
    HealthResponse,
    PaginatedResponse,
    ProgressResponse,
)
from .websearch import NullSearchProvider, get_search_provider

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["iris"])

VALID_MODES = {"local", "web", "combined"}
VALID_STATUSES = {"pending", "processing", "completed", "failed"}


def _resolve_language(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    if value.strip().lower() in {"auto", "detect"}:
        return None
    resolved = normalize_language(value)
    if resolved is None:
        raise HTTPException(
            status_code=422,
            detail="Unsupported language. Use en, fr, ar, or auto.",
        )
    return resolved


def _parse_options(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid options JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Options must be a JSON object.")
    try:
        parsed = AnalysisOptions(**payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return parsed.model_dump(exclude_none=True)


def _serialize_document(document: dict[str, Any], *, include_text: bool = False) -> dict[str, Any]:
    payload = {
        key: value
        for key, value in document.items()
        if key not in {"original_text", "normalized_text"}
    }
    text = document.get("original_text") or ""
    payload["text_preview"] = " ".join(text.split())[:280]
    payload["chunk_count"] = document.get("chunk_count", db.document_chunk_count(document["id"]))
    if include_text:
        payload["original_text"] = text
    return payload


def _analysis_summary(analysis: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": analysis["id"],
        "document_id": analysis.get("document_id"),
        "filename": analysis.get("filename"),
        "mode": analysis.get("mode"),
        "requested_language": analysis.get("requested_language"),
        "language": analysis.get("language"),
        "status": analysis.get("status"),
        "progress": analysis.get("progress", 0),
        "message": analysis.get("message"),
        "error": analysis.get("error"),
        "created_at": analysis.get("created_at"),
        "started_at": analysis.get("started_at"),
        "finished_at": analysis.get("finished_at"),
        "stats": analysis.get("stats", {}),
    }


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    provider = get_search_provider(settings)
    return HealthResponse(
        status="ok",
        service="iris-analysis-engine",
        version="0.2.0",
        database="ready" if settings.database_path.exists() else "initializing",
        embedding_backend=settings.embedding_backend,
        embedding_model=settings.embedding_model,
        search_provider=provider.name,
        web_search_configured=not isinstance(provider, NullSearchProvider),
    )


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #


@router.post("/analysis", status_code=202)
async def create_analysis(
    background: BackgroundTasks,
    file: UploadFile | None = File(default=None),
    text: str | None = Form(default=None),
    mode: str = Form(default="combined"),
    language: str | None = Form(default=None),
    options: str | None = Form(default=None),
) -> JSONResponse:
    settings = get_settings()
    if mode not in VALID_MODES:
        raise HTTPException(status_code=422, detail="mode must be local, web, or combined.")
    requested_language = _resolve_language(language)
    options_payload = _parse_options(options)

    if file is not None and file.filename:
        data = await file.read()
        filename = file.filename
        try:
            validate_upload(filename, len(data), settings)
        except DocumentError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    elif text and text.strip():
        cleaned = text.strip()
        if len(cleaned) < 20:
            raise HTTPException(status_code=422, detail="Text must contain at least 20 characters.")
        if len(cleaned) > settings.max_text_chars:
            raise HTTPException(status_code=413, detail="Text exceeds the configured maximum length.")
        data = cleaned.encode("utf-8")
        filename = "submitted-text.txt"
    else:
        raise HTTPException(status_code=400, detail="Provide a file or text to analyse.")

    try:
        document, _, duplicate = ingest_document(
            data=data,
            filename=filename,
            language=requested_language,
            origin="analysis",
            provider=None,
            settings=settings,
        )
    except DocumentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    analysis = db.create_analysis(
        document_id=document["id"],
        filename=filename,
        mode=mode,
        requested_language=requested_language,
        language=document.get("language"),
        options=options_payload,
    )
    background.add_task(run_analysis_job, analysis["id"])
    return JSONResponse(
        status_code=202,
        content={
            "id": analysis["id"],
            "status": analysis["status"],
            "progress": analysis["progress"],
            "document_id": document["id"],
            "filename": filename,
            "mode": mode,
            "language": document.get("language"),
            "duplicate_document": duplicate,
            "message": "Analysis queued.",
        },
    )


@router.get("/analysis", response_model=PaginatedResponse)
def list_analyses(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    status: str | None = Query(default=None),
    q: str | None = Query(default=None, max_length=200),
) -> PaginatedResponse:
    if status and status not in VALID_STATUSES:
        raise HTTPException(status_code=422, detail="Unknown analysis status.")
    items, total = db.list_analyses(status=status, query=q, limit=limit, offset=offset)
    return PaginatedResponse(
        items=[_analysis_summary(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/analysis/{analysis_id}", response_model=AnalysisDetailResponse)
def get_analysis(analysis_id: str) -> AnalysisDetailResponse:
    bundle = db.get_analysis_bundle(analysis_id)
    if not bundle:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return AnalysisDetailResponse(**bundle)


@router.get("/analysis/{analysis_id}/progress", response_model=ProgressResponse)
def analysis_progress(analysis_id: str) -> ProgressResponse:
    analysis = db.get_analysis(analysis_id)
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return ProgressResponse(
        id=analysis["id"],
        status=analysis["status"],
        progress=analysis["progress"],
        message=analysis.get("message"),
        error=analysis.get("error"),
        created_at=analysis["created_at"],
        started_at=analysis.get("started_at"),
        finished_at=analysis.get("finished_at"),
    )


@router.delete("/analysis/{analysis_id}")
def delete_analysis(analysis_id: str) -> dict[str, bool]:
    deleted = db.delete_analysis(analysis_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return {"deleted": True}


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #


@router.post("/documents")
async def create_document(
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
) -> JSONResponse:
    settings = get_settings()
    if not file.filename:
        raise HTTPException(status_code=400, detail="A file name is required.")
    data = await file.read()
    requested_language = _resolve_language(language)
    try:
        document, _, duplicate = ingest_document(
            data=data,
            filename=file.filename,
            language=requested_language,
            origin="library",
            provider=get_embedding_provider(settings),
            settings=settings,
        )
    except DocumentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return JSONResponse(
        status_code=200 if duplicate else 201,
        content={
            "document": _serialize_document(document),
            "duplicate": duplicate,
        },
    )


@router.get("/documents", response_model=PaginatedResponse)
def list_documents(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    q: str | None = Query(default=None, max_length=200),
    language: str | None = Query(default=None),
) -> PaginatedResponse:
    resolved = _resolve_language(language)
    items, total = db.list_documents(
        query=q, language=resolved, origin="library", limit=limit, offset=offset
    )
    return PaginatedResponse(
        items=[_serialize_document(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/documents/{document_id}")
def get_document(document_id: str, include_text: bool = Query(default=False)) -> dict[str, Any]:
    document = db.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    chunks = db.get_chunks(document_id)
    payload = _serialize_document(document, include_text=include_text)
    payload["chunks"] = [
        {
            "id": chunk["id"],
            "ordinal": chunk["ordinal"],
            "start_offset": chunk["start_offset"],
            "end_offset": chunk["end_offset"],
            "page": chunk.get("page"),
            "language": chunk.get("language"),
            "token_count": chunk.get("token_count"),
        }
        for chunk in chunks
    ]
    return payload


@router.patch("/documents/{document_id}")
def update_document(document_id: str, payload: DocumentUpdate) -> dict[str, Any]:
    if not db.get_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    updated = db.update_document(document_id, name=payload.name, language=payload.language)
    if not updated:
        raise HTTPException(status_code=404, detail="Document not found.")
    return _serialize_document(updated)


@router.delete("/documents/{document_id}")
def delete_document(document_id: str) -> dict[str, bool]:
    deleted = db.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    from .retrieval import get_local_index

    get_local_index().invalidate()
    return {"deleted": True}
