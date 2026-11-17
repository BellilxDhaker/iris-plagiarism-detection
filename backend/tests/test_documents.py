import io

import pytest

from backend.app import database as db
from backend.app.config import get_settings
from backend.app.documents import DocumentError, extract_document, ingest_document, validate_upload
from backend.app.embeddings import get_embedding_provider


def _docx_bytes(lines: list[str]) -> bytes:
    docx = pytest.importorskip("docx")
    document = docx.Document()
    for line in lines:
        document.add_paragraph(line)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_validate_upload_rejects_unknown_extension_and_oversized_file():
    settings = get_settings()
    with pytest.raises(DocumentError):
        validate_upload("notes.exe", 10, settings)
    with pytest.raises(DocumentError):
        validate_upload("notes.pdf", settings.max_upload_bytes + 1, settings)
    assert validate_upload("notes.TXT", 10, settings) == ".txt"


def test_extract_txt_supports_utf8_and_latin1():
    extracted = extract_document("Résumé en français.".encode("utf-8"), "notes.txt")
    assert "Résumé" in extracted.text
    extracted = extract_document("café".encode("latin-1"), "notes.txt")
    assert "café" in extracted.text


def test_extract_docx_preserves_paragraphs_and_page_span():
    payload = _docx_bytes(["First paragraph about similarity.", "Second paragraph about evidence."])
    extracted = extract_document(payload, "report.docx")
    assert "First paragraph" in extracted.text
    assert "Second paragraph" in extracted.text
    assert extracted.pages and extracted.pages[0].page == 1


def test_ingest_document_deduplicates_and_persists_chunks():
    settings = get_settings()
    provider = get_embedding_provider(settings)
    text = (
        "Reference document one explains the comparison pipeline. "
        "Reference document one also describes evidence collection. "
        "Reference document one ends with a review policy statement."
    ).encode("utf-8")
    first, chunks, duplicate = ingest_document(
        data=text,
        filename="reference.txt",
        language="en",
        origin="library",
        provider=provider,
        settings=settings,
    )
    assert duplicate is False
    assert chunks
    assert db.get_document(first["id"]) is not None
    assert db.document_chunk_count(first["id"]) == len(chunks)

    second, second_chunks, duplicate = ingest_document(
        data=text,
        filename="reference-copy.txt",
        language="en",
        origin="library",
        provider=provider,
        settings=settings,
    )
    assert duplicate is True
    assert second["id"] == first["id"]
    assert len(second_chunks) == len(chunks)

    submitted, submitted_chunks, duplicate = ingest_document(
        data=text,
        filename="reference-copy.txt",
        language="en",
        origin="analysis",
        provider=None,
        settings=settings,
    )
    assert duplicate is False
    assert submitted["id"] != first["id"]
    assert submitted["origin"] == "analysis"
    assert len(submitted_chunks) == len(chunks)


def test_ingest_document_rejects_empty_file():
    with pytest.raises(DocumentError):
        ingest_document(
            data=b"   ",
            filename="empty.txt",
            language="en",
            origin="library",
            provider=None,
            settings=get_settings(),
        )
