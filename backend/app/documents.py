"""Document validation, text extraction, and library ingestion."""

from __future__ import annotations

import hashlib
import io
import logging
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Settings, get_settings
from .database import (
    create_document,
    find_document_by_hash,
    get_chunks,
    replace_chunks,
    save_embedding,
)
from .languages import detect_language, normalize_language
from .preprocessing import SegmentationConfig, Chunk, normalize_text, segment_document

logger = logging.getLogger(__name__)


class DocumentError(ValueError):
    """Raised when a document cannot be validated or processed."""


@dataclass
class PageSpan:
    page: int
    start: int
    end: int


@dataclass
class ExtractedDocument:
    text: str
    mime_type: str
    pages: list[PageSpan] = field(default_factory=list)
    page_count: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


TEXT_EXTENSIONS = {".txt", ".md", ".csv"}
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}

MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
}


def validate_upload(filename: str | None, size_bytes: int, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    if not filename:
        raise DocumentError("A file name is required.")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DocumentError(
            f"Unsupported file type '{suffix or 'unknown'}'. Supported: PDF, DOCX, TXT."
        )
    if size_bytes <= 0:
        raise DocumentError("The uploaded file is empty.")
    if size_bytes > settings.max_upload_bytes:
        raise DocumentError(
            f"File exceeds the {settings.max_upload_bytes // (1024 * 1024)} MB upload limit."
        )
    return suffix


def safe_filename(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name)
    return cleaned.strip("._") or "document"


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_txt(data: bytes, suffix: str) -> ExtractedDocument:
    text = _decode_text(data).replace("\r\n", "\n").replace("\r", "\n")
    pages = [PageSpan(page=1, start=0, end=len(text))] if text else []
    return ExtractedDocument(
        text=text,
        mime_type=MIME_TYPES.get(suffix, "text/plain"),
        pages=pages,
        page_count=1 if text else 0,
        metadata={"encoding_normalized": True},
    )


def _extract_docx(data: bytes) -> ExtractedDocument:
    try:
        from docx import Document  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise DocumentError(
            "DOCX support requires python-docx. Install backend requirements."
        ) from exc
    try:
        document = Document(io.BytesIO(data))
    except Exception as exc:
        raise DocumentError("The DOCX file is corrupted or unreadable.") from exc

    parts: list[str] = []
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text)
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    text = "\n".join(parts)
    if not text.strip():
        raise DocumentError("The DOCX file contains no extractable text.")

    metadata: dict[str, Any] = {}
    props = document.core_properties
    for key in ("title", "author", "subject", "created", "modified"):
        value = getattr(props, key, None)
        if value:
            metadata[key] = str(value)
    pages = [PageSpan(page=1, start=0, end=len(text))]
    return ExtractedDocument(
        text=text,
        mime_type=MIME_TYPES[".docx"],
        pages=pages,
        page_count=1,
        metadata=metadata,
    )


def _extract_pdf_with_fitz(data: bytes) -> ExtractedDocument:
    import fitz  # type: ignore

    try:
        pdf = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise DocumentError("The PDF file is corrupted or unreadable.") from exc

    parts: list[str] = []
    pages: list[PageSpan] = []
    cursor = 0
    for index, page in enumerate(pdf):
        page_text = page.get_text("text")
        if parts:
            separator = "\n\n"
            parts.append(separator)
            cursor += len(separator)
        start = cursor
        parts.append(page_text)
        cursor += len(page_text)
        pages.append(PageSpan(page=index + 1, start=start, end=cursor))
    text = "".join(parts)
    metadata: dict[str, Any] = {}
    for key, value in (pdf.metadata or {}).items():
        if value:
            metadata[str(key)] = str(value)
    page_count = pdf.page_count
    pdf.close()
    if not text.strip():
        raise DocumentError("The PDF file contains no extractable text.")
    return ExtractedDocument(
        text=text,
        mime_type=MIME_TYPES[".pdf"],
        pages=pages,
        page_count=page_count,
        metadata=metadata,
    )


def _extract_pdf_with_pypdf(data: bytes) -> ExtractedDocument:
    from pypdf import PdfReader  # type: ignore

    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise DocumentError("The PDF file is corrupted or unreadable.") from exc

    parts: list[str] = []
    pages: list[PageSpan] = []
    cursor = 0
    for index, page in enumerate(reader.pages):
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""
        if parts:
            separator = "\n\n"
            parts.append(separator)
            cursor += len(separator)
        start = cursor
        parts.append(page_text)
        cursor += len(page_text)
        pages.append(PageSpan(page=index + 1, start=start, end=cursor))
    text = "".join(parts)
    metadata: dict[str, Any] = {}
    if reader.metadata:
        for key, value in reader.metadata.items():
            if value:
                metadata[str(key)] = str(value)
    if not text.strip():
        raise DocumentError("The PDF file contains no extractable text.")
    return ExtractedDocument(
        text=text,
        mime_type=MIME_TYPES[".pdf"],
        pages=pages,
        page_count=len(reader.pages),
        metadata=metadata,
    )


def _extract_pdf(data: bytes) -> ExtractedDocument:
    try:  # PyMuPDF is the preferred extractor.
        return _extract_pdf_with_fitz(data)
    except ImportError:
        pass
    try:
        return _extract_pdf_with_pypdf(data)
    except ImportError as exc:
        raise DocumentError(
            "PDF support requires PyMuPDF or pypdf. Install backend requirements."
        ) from exc


def extract_document(data: bytes, filename: str) -> ExtractedDocument:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        extracted = _extract_pdf(data)
    elif suffix == ".docx":
        extracted = _extract_docx(data)
    elif suffix in TEXT_EXTENSIONS:
        extracted = _extract_txt(data, suffix)
    else:
        raise DocumentError(f"Unsupported file type: {suffix}")
    if not extracted.text.strip():
        raise DocumentError("The document contains no extractable text.")
    return extracted


def page_lookup(pages: list[PageSpan]) -> Any:
    starts = [span.start for span in pages]

    def lookup(offset: int) -> int | None:
        if not pages:
            return None
        index = bisect_right(starts, offset) - 1
        if index < 0:
            return None
        span = pages[index]
        if span.start <= offset <= span.end:
            return span.page
        return None

    return lookup


def ingest_document(
    *,
    data: bytes,
    filename: str,
    language: str | None = None,
    origin: str = "library",
    provider: Any | None = None,
    settings: Settings | None = None,
) -> tuple[dict[str, Any], list[Chunk], bool]:
    """Validate, extract, normalize, segment, persist, and embed a document.

    Returns ``(document, chunks, duplicate)``.  Duplicate uploads (same SHA-256)
    reuse the stored document instead of creating a second copy.
    """

    settings = settings or get_settings()
    suffix = validate_upload(filename, len(data), settings)
    sha256 = hashlib.sha256(data).hexdigest()

    existing = find_document_by_hash(sha256, origin)
    if existing:
        document = dict(existing)
        document["metadata"] = _safe_json(document.pop("metadata_json", "{}"))
        chunks = _chunks_from_rows(get_chunks(document["id"]))
        return document, chunks, True

    extracted = extract_document(data, filename)
    requested = normalize_language(language)
    detected = requested or detect_language(extracted.text)
    normalized = normalize_text(extracted.text, detected)
    config = SegmentationConfig(
        target_chars=settings.chunk_target_chars,
        overlap_chars=settings.chunk_overlap_chars,
        min_chars=settings.chunk_min_chars,
        max_chars=settings.chunk_max_chars,
    )
    document_id = hashlib.sha256(f"{sha256}:{origin}:{filename}".encode("utf-8")).hexdigest()[:24]
    chunks = segment_document(
        extracted.text,
        normalized,
        document_id,
        detected,
        config,
        page_lookup(extracted.pages),
    )
    if not chunks:
        raise DocumentError("The document could not be segmented into passages.")

    storage_path: Path | None = None
    try:
        safe = safe_filename(filename)
        storage_path = settings.uploads_dir / f"{document_id}-{safe}"
        storage_path.write_bytes(data)
    except OSError as exc:  # pragma: no cover - filesystem dependent
        logger.warning("Could not persist uploaded file: %s", exc)
        storage_path = None

    document = create_document(
        name=Path(filename).stem or filename,
        original_filename=filename,
        mime_type=extracted.mime_type,
        size_bytes=len(data),
        sha256=sha256,
        language=detected,
        page_count=extracted.page_count,
        char_count=len(extracted.text),
        metadata=extracted.metadata,
        original_text=extracted.text,
        normalized_text=normalized.text,
        storage_path=str(storage_path) if storage_path else None,
        origin=origin,
    )
    replace_chunks(document["id"], chunks)

    if provider is not None and chunks:
        from .embeddings import embed_chunks

        vectors = embed_chunks([chunk.normalized_text for chunk in chunks], provider)
        for chunk, vector in zip(chunks, vectors):
            save_embedding(
                chunk.id,
                document["id"],
                provider.model_name,
                int(vector.shape[0]),
                vector.astype("float32").tobytes(),
            )

    document["metadata"] = extracted.metadata
    document["chunk_count"] = len(chunks)
    return document, chunks, False


def ensure_document_embeddings(
    document_id: str,
    chunks: list[Chunk] | None = None,
    provider: Any | None = None,
) -> None:
    """Compute missing embeddings for a document (incremental cache)."""

    if provider is None:
        return
    from .database import get_document_embeddings
    from .embeddings import embed_chunks

    rows = chunks if chunks is not None else _chunks_from_rows(get_chunks(document_id))
    if not rows:
        return
    existing = get_document_embeddings(document_id, provider.model_name)
    missing = [chunk for chunk in rows if chunk.id not in existing]
    if not missing:
        return
    vectors = embed_chunks([chunk.normalized_text for chunk in missing], provider)
    for chunk, vector in zip(missing, vectors):
        save_embedding(
            chunk.id,
            document_id,
            provider.model_name,
            int(vector.shape[0]),
            vector.astype("float32").tobytes(),
        )


def _chunks_from_rows(rows: list[dict[str, Any]]) -> list[Chunk]:
    return [
        Chunk(
            id=row["id"],
            document_id=row["document_id"],
            ordinal=row["ordinal"],
            text=row["text"],
            normalized_text=row["normalized_text"],
            start_offset=row["start_offset"],
            end_offset=row["end_offset"],
            page=row.get("page"),
            language=row.get("language"),
            token_count=row.get("token_count", 0),
        )
        for row in rows
    ]


def _safe_json(value: str) -> dict[str, Any]:
    import json

    try:
        result = json.loads(value)
        return result if isinstance(result, dict) else {}
    except (TypeError, ValueError):
        return {}
