# Iris analysis engine

Run from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
# Optional: PDF parsing and sentence-transformer embeddings
pip install -r backend\requirements-ml.txt
uvicorn backend.app.main:app --reload --port 8000
```

Configuration comes from process environment variables. See `../.env.example` for the full
list. The API exposes `/api/health`, `/docs`, `/api/analysis`, `/api/documents`, and
`/api/research/*`.

## Storage

SQLite tables are created on startup in `IRIS_DATA_DIR` (default `backend/data`):

- `documents`, `chunks`, `embeddings`
- `analyses`, `analysis_results`, `matched_passages`
- `web_sources`
- `experiments`, `experiment_results`
- `app_settings`

The local retrieval index only includes documents with `origin='library'`. Uploaded analysis
documents use `origin='analysis'` and are never used as sources for later analyses.

## Embedding backend

`IRIS_EMBEDDING_BACKEND` accepts `auto`, `hashing`, or `sentence-transformers`.

- `hashing` is deterministic, dependency-light, and reports `hashing-ngram-v1`.
- `sentence-transformers` uses `IRIS_EMBEDDING_MODEL` (default:
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`).
- `auto` tries sentence-transformers and falls back to hashing with a logged warning.

The backend and model actually used are stored in every analysis stats payload and shown in the
UI and reports. A missing semantic score is never replaced with a fabricated value.

## Tests

```powershell
pip install -r backend\requirements-dev.txt
python -m pytest -q backend\tests
```

Tests run against temporary data directories with `IRIS_EMBEDDING_BACKEND=hashing` and
`IRIS_WEB_PROVIDER=none`.
