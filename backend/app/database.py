"""SQLite persistence layer.

The module deliberately uses the standard-library ``sqlite3`` driver: it keeps
the research build light-weight, works on CPU-only machines, and avoids hidden
ORM behaviour in an application whose reproducibility matters.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from .config import get_settings


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    original_filename TEXT,
    mime_type TEXT,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    sha256 TEXT NOT NULL,
    language TEXT,
    page_count INTEGER,
    char_count INTEGER NOT NULL DEFAULT 0,
    origin TEXT NOT NULL DEFAULT 'library',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    original_text TEXT NOT NULL,
    normalized_text TEXT NOT NULL,
    storage_path TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_sha_origin ON documents(sha256, origin);
CREATE INDEX IF NOT EXISTS idx_documents_origin ON documents(origin);
CREATE INDEX IF NOT EXISTS idx_documents_language ON documents(language);
CREATE INDEX IF NOT EXISTS idx_documents_created ON documents(created_at);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    normalized_text TEXT NOT NULL,
    start_offset INTEGER NOT NULL,
    end_offset INTEGER NOT NULL,
    page INTEGER,
    language TEXT,
    token_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE(document_id, ordinal)
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);

CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    vector BLOB NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_embeddings_document ON embeddings(document_id);
CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings(model);

CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY,
    document_id TEXT REFERENCES documents(id) ON DELETE SET NULL,
    filename TEXT,
    mode TEXT NOT NULL,
    requested_language TEXT,
    language TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    progress INTEGER NOT NULL DEFAULT 0,
    message TEXT,
    error TEXT,
    options_json TEXT NOT NULL DEFAULT '{}',
    stats_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_analyses_status ON analyses(status);
CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at);

CREATE TABLE IF NOT EXISTS analysis_results (
    id TEXT PRIMARY KEY,
    analysis_id TEXT NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    source_type TEXT NOT NULL,
    source_document_id TEXT,
    source_url TEXT,
    source_title TEXT,
    source_language TEXT,
    score_fixed REAL NOT NULL DEFAULT 0,
    score_adaptive REAL NOT NULL DEFAULT 0,
    components_json TEXT NOT NULL DEFAULT '{}',
    coverage REAL NOT NULL DEFAULT 0,
    match_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_results_analysis ON analysis_results(analysis_id);

CREATE TABLE IF NOT EXISTS matched_passages (
    id TEXT PRIMARY KEY,
    result_id TEXT NOT NULL REFERENCES analysis_results(id) ON DELETE CASCADE,
    submitted_start INTEGER NOT NULL,
    submitted_end INTEGER NOT NULL,
    submitted_text TEXT NOT NULL,
    source_start INTEGER NOT NULL,
    source_end INTEGER NOT NULL,
    source_text TEXT NOT NULL,
    source_page INTEGER,
    language_a TEXT,
    language_b TEXT,
    score_fixed REAL NOT NULL DEFAULT 0,
    score_adaptive REAL NOT NULL DEFAULT 0,
    components_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_matches_result ON matched_passages(result_id);

CREATE TABLE IF NOT EXISTS web_sources (
    id TEXT PRIMARY KEY,
    url TEXT NOT NULL UNIQUE,
    title TEXT,
    text TEXT,
    status TEXT NOT NULL,
    error TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    dataset_name TEXT,
    dataset_path TEXT,
    config_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_experiments_status ON experiments(status);

CREATE TABLE IF NOT EXISTS experiment_results (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    method TEXT NOT NULL,
    dataset TEXT,
    split TEXT,
    language TEXT,
    scenario TEXT,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_experiment_results_experiment ON experiment_results(experiment_id);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id() -> str:
    return uuid.uuid4().hex


def _connect() -> sqlite3.Connection:
    settings = get_settings()
    settings.ensure_directories()
    connection = sqlite3.connect(str(settings.database_path), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def connection() -> Iterator[sqlite3.Connection]:
    conn = _connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    settings = get_settings()
    settings.ensure_directories()
    with connection() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)


def _dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {key: row[key] for key in row.keys()}


def _loads(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #


def find_document_by_hash(sha256: str, origin: str | None = None) -> dict[str, Any] | None:
    with connection() as conn:
        if origin is None:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256 = ? ORDER BY created_at LIMIT 1",
                (sha256,),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256 = ? AND origin = ?",
                (sha256, origin),
            ).fetchone()
    return _dict(row)


def create_document(
    *,
    name: str,
    original_filename: str | None,
    mime_type: str | None,
    size_bytes: int,
    sha256: str,
    language: str | None,
    page_count: int | None,
    char_count: int,
    metadata: dict[str, Any] | None,
    original_text: str,
    normalized_text: str,
    storage_path: str | None,
    origin: str = "library",
) -> dict[str, Any]:
    document_id = new_id()
    timestamp = utc_now()
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO documents (
                id, name, original_filename, mime_type, size_bytes, sha256, language,
                page_count, char_count, origin, metadata_json, original_text,
                normalized_text, storage_path, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                name,
                original_filename,
                mime_type,
                size_bytes,
                sha256,
                language,
                page_count,
                char_count,
                origin,
                json.dumps(metadata or {}, ensure_ascii=False),
                original_text,
                normalized_text,
                storage_path,
                timestamp,
                timestamp,
            ),
        )
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
    return _dict(row) or {}


def get_document(document_id: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
    document = _dict(row)
    if document:
        document["metadata"] = _loads(document.pop("metadata_json", "{}"), {})
    return document


def update_document(document_id: str, *, name: str | None = None, language: str | None = None) -> dict[str, Any] | None:
    fields: list[str] = []
    values: list[Any] = []
    if name is not None:
        fields.append("name = ?")
        values.append(name)
    if language is not None:
        fields.append("language = ?")
        values.append(language)
    if not fields:
        return get_document(document_id)
    fields.append("updated_at = ?")
    values.append(utc_now())
    values.append(document_id)
    with connection() as conn:
        conn.execute(f"UPDATE documents SET {', '.join(fields)} WHERE id = ?", values)
    return get_document(document_id)


def list_documents(
    *,
    query: str | None = None,
    language: str | None = None,
    origin: str | None = "library",
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    clauses: list[str] = []
    values: list[Any] = []
    if origin:
        clauses.append("origin = ?")
        values.append(origin)
    if language:
        clauses.append("language = ?")
        values.append(language)
    if query:
        clauses.append("name LIKE ?")
        values.append(f"%{query}%")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with connection() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM documents {where}", values).fetchone()[0]
        rows = conn.execute(
            f"""
            SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id) AS chunk_count
            FROM documents d {where}
            ORDER BY d.created_at DESC LIMIT ? OFFSET ?
            """,
            [*values, limit, offset],
        ).fetchall()
    items = []
    for row in rows:
        item = _dict(row) or {}
        item.pop("original_text", None)
        item.pop("normalized_text", None)
        item["metadata"] = _loads(item.pop("metadata_json", "{}"), {})
        items.append(item)
    return items, int(total)


def delete_document(document_id: str) -> bool:
    with connection() as conn:
        cursor = conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return cursor.rowcount > 0


def document_chunk_count(document_id: str) -> int:
    with connection() as conn:
        row = conn.execute("SELECT COUNT(*) FROM chunks WHERE document_id = ?", (document_id,)).fetchone()
    return int(row[0]) if row else 0


# --------------------------------------------------------------------------- #
# Chunks and embeddings
# --------------------------------------------------------------------------- #


def replace_chunks(document_id: str, chunks: Sequence[Any]) -> None:
    timestamp = utc_now()
    with connection() as conn:
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        conn.executemany(
            """
            INSERT INTO chunks (
                id, document_id, ordinal, text, normalized_text, start_offset,
                end_offset, page, language, token_count, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    chunk.id,
                    document_id,
                    chunk.ordinal,
                    chunk.text,
                    chunk.normalized_text,
                    chunk.start_offset,
                    chunk.end_offset,
                    chunk.page,
                    chunk.language,
                    chunk.token_count,
                    timestamp,
                )
                for chunk in chunks
            ],
        )


def get_chunks(document_id: str) -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM chunks WHERE document_id = ? ORDER BY ordinal", (document_id,)
        ).fetchall()
    return [_dict(row) or {} for row in rows]


def count_chunks() -> int:
    with connection() as conn:
        row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
    return int(row[0]) if row else 0


def save_embedding(chunk_id: str, document_id: str, model: str, dimension: int, vector: bytes) -> None:
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO embeddings (chunk_id, document_id, model, dimension, vector, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(chunk_id) DO UPDATE SET
                model = excluded.model,
                dimension = excluded.dimension,
                vector = excluded.vector,
                created_at = excluded.created_at
            """,
            (chunk_id, document_id, model, dimension, vector, utc_now()),
        )


def get_embedding(chunk_id: str, model: str) -> bytes | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT vector FROM embeddings WHERE chunk_id = ? AND model = ?", (chunk_id, model)
        ).fetchone()
    return bytes(row[0]) if row else None


def get_document_embeddings(document_id: str, model: str) -> dict[str, bytes]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT chunk_id, vector FROM embeddings WHERE document_id = ? AND model = ?",
            (document_id, model),
        ).fetchall()
    return {row["chunk_id"]: bytes(row["vector"]) for row in rows}


def load_index_records(model: str, exclude_document_id: str | None = None) -> list[dict[str, Any]]:
    clauses = ["e.model = ?", "d.origin = 'library'"]
    values: list[Any] = [model]
    if exclude_document_id:
        clauses.append("e.document_id != ?")
        values.append(exclude_document_id)
    where = " AND ".join(clauses)
    with connection() as conn:
        rows = conn.execute(
            f"""
            SELECT c.id AS chunk_id, c.document_id, c.text, c.normalized_text,
                   c.start_offset, c.end_offset, c.page, c.language,
                   d.name AS document_name, d.original_filename,
                   e.vector, e.dimension
            FROM embeddings e
            JOIN chunks c ON c.id = e.chunk_id
            JOIN documents d ON d.id = c.document_id
            WHERE {where}
            """,
            values,
        ).fetchall()
    return [_dict(row) or {} for row in rows]


def index_signature(model: str) -> str:
    with connection() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS total, COALESCE(MAX(e.created_at), '') AS latest
            FROM embeddings e
            JOIN documents d ON d.id = e.document_id
            WHERE e.model = ? AND d.origin = 'library'
            """,
            (model,),
        ).fetchone()
    return f"{row['total']}:{row['latest']}"


# --------------------------------------------------------------------------- #
# Analyses
# --------------------------------------------------------------------------- #


def create_analysis(
    *,
    document_id: str | None,
    filename: str | None,
    mode: str,
    requested_language: str | None,
    language: str | None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    analysis_id = new_id()
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO analyses (
                id, document_id, filename, mode, requested_language, language,
                status, progress, options_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?)
            """,
            (
                analysis_id,
                document_id,
                filename,
                mode,
                requested_language,
                language,
                json.dumps(options or {}, ensure_ascii=False),
                utc_now(),
            ),
        )
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    return _dict(row) or {}


def update_analysis(
    analysis_id: str,
    *,
    status: str | None = None,
    progress: int | None = None,
    message: str | None = None,
    error: str | None = None,
    stats: dict[str, Any] | None = None,
    started: bool = False,
    finished: bool = False,
) -> None:
    fields: list[str] = []
    values: list[Any] = []
    if status is not None:
        fields.append("status = ?")
        values.append(status)
    if progress is not None:
        fields.append("progress = ?")
        values.append(max(0, min(100, progress)))
    if message is not None:
        fields.append("message = ?")
        values.append(message)
    if error is not None:
        fields.append("error = ?")
        values.append(error)
    if stats is not None:
        fields.append("stats_json = ?")
        values.append(json.dumps(stats, ensure_ascii=False))
    if started:
        fields.append("started_at = ?")
        values.append(utc_now())
    if finished:
        fields.append("finished_at = ?")
        values.append(utc_now())
    if not fields:
        return
    values.append(analysis_id)
    with connection() as conn:
        conn.execute(f"UPDATE analyses SET {', '.join(fields)} WHERE id = ?", values)


def get_analysis(analysis_id: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    analysis = _dict(row)
    if analysis:
        analysis["options"] = _loads(analysis.pop("options_json", "{}"), {})
        analysis["stats"] = _loads(analysis.pop("stats_json", "{}"), {})
    return analysis


def list_analyses(
    *,
    status: str | None = None,
    query: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    clauses: list[str] = []
    values: list[Any] = []
    if status:
        clauses.append("status = ?")
        values.append(status)
    if query:
        clauses.append("filename LIKE ?")
        values.append(f"%{query}%")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with connection() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM analyses {where}", values).fetchone()[0]
        rows = conn.execute(
            f"SELECT * FROM analyses {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            [*values, limit, offset],
        ).fetchall()
    items = []
    for row in rows:
        item = _dict(row) or {}
        item["stats"] = _loads(item.pop("stats_json", "{}"), {})
        item["options"] = _loads(item.pop("options_json", "{}"), {})
        items.append(item)
    return items, int(total)


def delete_analysis(analysis_id: str) -> bool:
    with connection() as conn:
        cursor = conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        return cursor.rowcount > 0


def save_analysis_result(analysis_id: str, data: dict[str, Any]) -> str:
    result_id = new_id()
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO analysis_results (
                id, analysis_id, source_type, source_document_id, source_url,
                source_title, source_language, score_fixed, score_adaptive,
                components_json, coverage, match_count, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result_id,
                analysis_id,
                data["source_type"],
                data.get("source_document_id"),
                data.get("source_url"),
                data.get("source_title"),
                data.get("source_language"),
                float(data.get("score_fixed", 0.0)),
                float(data.get("score_adaptive", 0.0)),
                json.dumps(data.get("components", {}), ensure_ascii=False),
                float(data.get("coverage", 0.0)),
                int(data.get("match_count", 0)),
                utc_now(),
            ),
        )
    return result_id


def save_matched_passage(result_id: str, data: dict[str, Any]) -> str:
    match_id = new_id()
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO matched_passages (
                id, result_id, submitted_start, submitted_end, submitted_text,
                source_start, source_end, source_text, source_page, language_a,
                language_b, score_fixed, score_adaptive, components_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                match_id,
                result_id,
                int(data.get("submitted_start", 0)),
                int(data.get("submitted_end", 0)),
                data.get("submitted_text", ""),
                int(data.get("source_start", 0)),
                int(data.get("source_end", 0)),
                data.get("source_text", ""),
                data.get("source_page"),
                data.get("language_a"),
                data.get("language_b"),
                float(data.get("score_fixed", 0.0)),
                float(data.get("score_adaptive", 0.0)),
                json.dumps(data.get("components", {}), ensure_ascii=False),
                utc_now(),
            ),
        )
    return match_id


def get_analysis_bundle(analysis_id: str) -> dict[str, Any] | None:
    analysis = get_analysis(analysis_id)
    if not analysis:
        return None
    with connection() as conn:
        result_rows = conn.execute(
            "SELECT * FROM analysis_results WHERE analysis_id = ? ORDER BY score_adaptive DESC",
            (analysis_id,),
        ).fetchall()
        results = []
        for row in result_rows:
            result = _dict(row) or {}
            result["components"] = _loads(result.pop("components_json", "{}"), {})
            match_rows = conn.execute(
                "SELECT * FROM matched_passages WHERE result_id = ? ORDER BY score_adaptive DESC",
                (result["id"],),
            ).fetchall()
            matches = []
            for match_row in match_rows:
                match = _dict(match_row) or {}
                match["components"] = _loads(match.pop("components_json", "{}"), {})
                matches.append(match)
            result["matches"] = matches
            results.append(result)
    analysis["results"] = results
    return analysis


# --------------------------------------------------------------------------- #
# Web source cache
# --------------------------------------------------------------------------- #


def get_web_source(url: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM web_sources WHERE url = ?", (url,)).fetchone()
    source = _dict(row)
    if source:
        source["metadata"] = _loads(source.pop("metadata_json", "{}"), {})
    return source


def save_web_source(
    *,
    url: str,
    title: str | None,
    text: str | None,
    status: str,
    error: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO web_sources (id, url, title, text, status, error, metadata_json, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(url) DO UPDATE SET
                title = excluded.title,
                text = excluded.text,
                status = excluded.status,
                error = excluded.error,
                metadata_json = excluded.metadata_json,
                fetched_at = excluded.fetched_at
            """,
            (
                new_id(),
                url,
                title,
                text,
                status,
                error,
                json.dumps(metadata or {}, ensure_ascii=False),
                utc_now(),
            ),
        )


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #


def create_experiment(
    *,
    name: str,
    dataset_name: str | None,
    dataset_path: str | None,
    config: dict[str, Any] | None,
) -> dict[str, Any]:
    experiment_id = new_id()
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO experiments (id, name, dataset_name, dataset_path, config_json, status, created_at)
            VALUES (?, ?, ?, ?, ?, 'pending', ?)
            """,
            (
                experiment_id,
                name,
                dataset_name,
                dataset_path,
                json.dumps(config or {}, ensure_ascii=False),
                utc_now(),
            ),
        )
        row = conn.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
    experiment = _dict(row) or {}
    experiment["config"] = _loads(experiment.pop("config_json", "{}"), {})
    return experiment


def update_experiment(
    experiment_id: str,
    *,
    status: str | None = None,
    error: str | None = None,
    started: bool = False,
    finished: bool = False,
) -> None:
    fields: list[str] = []
    values: list[Any] = []
    if status is not None:
        fields.append("status = ?")
        values.append(status)
    if error is not None:
        fields.append("error = ?")
        values.append(error)
    if started:
        fields.append("started_at = ?")
        values.append(utc_now())
    if finished:
        fields.append("finished_at = ?")
        values.append(utc_now())
    if not fields:
        return
    values.append(experiment_id)
    with connection() as conn:
        conn.execute(f"UPDATE experiments SET {', '.join(fields)} WHERE id = ?", values)


def get_experiment(experiment_id: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
    experiment = _dict(row)
    if experiment:
        experiment["config"] = _loads(experiment.pop("config_json", "{}"), {})
    return experiment


def list_experiments(limit: int = 50, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
    with connection() as conn:
        total = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
        rows = conn.execute(
            "SELECT * FROM experiments ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
    items = []
    for row in rows:
        item = _dict(row) or {}
        item["config"] = _loads(item.pop("config_json", "{}"), {})
        items.append(item)
    return items, int(total)


def save_experiment_result(
    experiment_id: str,
    *,
    method: str,
    dataset: str | None,
    split: str | None,
    language: str | None,
    scenario: str | None,
    metrics: dict[str, Any],
) -> None:
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO experiment_results (
                id, experiment_id, method, dataset, split, language, scenario,
                metrics_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_id(),
                experiment_id,
                method,
                dataset,
                split,
                language,
                scenario,
                json.dumps(metrics, ensure_ascii=False),
                utc_now(),
            ),
        )


def get_experiment_results(experiment_id: str) -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM experiment_results WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchall()
    results = []
    for row in rows:
        item = _dict(row) or {}
        item["metrics"] = _loads(item.pop("metrics_json", "{}"), {})
        results.append(item)
    return results


def all_experiment_results() -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute("SELECT * FROM experiment_results").fetchall()
    results = []
    for row in rows:
        item = _dict(row) or {}
        item["metrics"] = _loads(item.pop("metrics_json", "{}"), {})
        results.append(item)
    return results
