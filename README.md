# Iris - Adaptive Multilingual Hybrid Similarity Fusion

Iris is a research-oriented plagiarism **evidence** system for English, French, and Arabic
documents. It combines lexical, character/sequence, and multilingual semantic signals into
fixed and adaptive fusion scores, retrieves candidate passages from a local library (and
optionally the web), and presents matched passages for human review.

Similarity is an investigative signal, not proof of plagiarism. The system reports only the
sources and components it actually checked.

## What is implemented

- FastAPI backend with SQLite persistence (documents, chunks, embeddings, analyses, matches,
  web cache, experiments).
- Document ingestion for TXT/MD/CSV, DOCX, and PDF (PDF requires optional PyMuPDF or pypdf).
- Language-aware normalization with per-character offset maps, sentence segmentation, and
  overlapping chunks that preserve original spans.
- Similarity components:
  - **E1** TF-IDF lexical cosine with Jaccard/overlap/matched terms.
  - **E2** character n-gram Jaccard plus SequenceMatcher/LCS evidence.
  - **E3** multilingual semantic cosine (sentence-transformers when installed; deterministic
    hashing fallback otherwise, clearly labelled in every result).
  - **E4** fixed fusion `S = 0.30 L + 0.55 E + 0.15 C`, renormalized when a component is
    unavailable.
  - **E5** adaptive softmax-gate fusion with a documented, configurable prior.
- Local retrieval using pure-Python BM25 + vector search with reciprocal-rank fusion. Only
  documents with `origin='library'` are indexed; submitted analyses are excluded.
- Optional web discovery (OpenAlex by default, Tavily when configured) with robots.txt checks,
  page caching, rate/size limits, and explicit coverage limitations.
- Research evaluation runner for E1-E5 plus ablations (`E4-no-*`, `E5-no-*`), validation-only
  threshold tuning, grouped leakage-safe splits, classification/retrieval/localization/efficiency
  metrics, and CSV/JSON artifacts. No metric is fabricated when data is missing.
- Next.js frontend with real upload/progress polling, evidence and component display, recent
  analyses, reference-library management, and research metrics.

## Run locally

### Backend

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
# Optional quality/format extras:
# pip install -r backend\requirements-ml.txt
uvicorn backend.app.main:app --reload --port 8000
```

API docs: `http://localhost:8000/docs`

The service runs with the core requirements alone. Without optional ML packages the semantic
component uses the deterministic `hashing-ngram-v1` fallback, and PDF uploads return a clear
dependency error. Every analysis records the embedding backend/model and search provider used.

### Frontend

```powershell
npm install
npm run dev
```

Open `http://localhost:3000`. If the API is remote, create `.env.local`:

```text
NEXT_PUBLIC_API_URL=http://localhost:8000
```

### Environment configuration

See `.env.example` for all settings. The backend reads process environment variables; it does
not load `.env` files itself. PowerShell example:

```powershell
$env:IRIS_EMBEDDING_BACKEND="hashing"
$env:IRIS_WEB_PROVIDER="none"
uvicorn backend.app.main:app --reload --port 8000
```

Useful settings include data/database paths, upload limits, chunking, fusion weights, decision
thresholds, embedding backend/model, CORS origins, and optional web provider credentials.

## API overview

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Service, database, embedding, and search configuration |
| POST | `/api/analysis` | Upload a file or text; returns `202` and an analysis id |
| GET | `/api/analysis` | Paginated analysis history |
| GET | `/api/analysis/{id}` | Full result with sources, passages, components, stats |
| GET | `/api/analysis/{id}/progress` | Poll status/progress |
| DELETE | `/api/analysis/{id}` | Delete an analysis |
| POST | `/api/documents` | Add a reference document to the library |
| GET | `/api/documents` | Paginated library documents |
| GET | `/api/documents/{id}` | Document metadata and chunk spans |
| PATCH | `/api/documents/{id}` | Rename or set language |
| DELETE | `/api/documents/{id}` | Remove a library document |
| GET | `/api/research/metrics` | Latest completed experiment payload |
| GET | `/api/research/comparison` | Comparison rows (E1-E5 + ablations) |
| GET | `/api/research/experiments` | Experiment history |
| GET | `/api/research/experiments/{id}` | Experiment detail and stored metrics |
| POST | `/api/research/experiments` | Upload JSONL/JSON dataset and run an experiment |

Analysis options (passed as a JSON string in the multipart `options` field) can override
`candidate_threshold`, `passage_threshold`, chunk sizes, and comparison limits.

## Research datasets

Datasets are **not downloaded**. Convert a corpus you are licensed to use into the documented
JSONL/JSON schema:

```json
{"id":"record-1","group":"source-family-7","submitted":"...","label":1,
 "scenario":"direct","language_pair":"en-fr",
 "sources":[{"id":"src-1","text":"...","language":"fr","url":null}],
 "annotations":[{"submitted_span":[0,120],"source_id":"src-1","source_span":[10,130]}]}
```

Run from the CLI:

```powershell
python -m backend.app.research.runner --dataset path\to\dataset.jsonl --name baseline
```

Or upload the dataset through `POST /api/research/experiments`. By default the request returns an
experiment id to poll; set `IRIS_ALLOW_SYNC_EXPERIMENTS=true` to permit `sync=true` (blocking)
runs.

Method labels:

- `E1` TF-IDF lexical
- `E2` character/sequence
- `E3` multilingual semantic
- `E4` fixed fusion
- `E5` adaptive fusion
- `E4-no-lexical`, `E4-no-semantic`, `E4-no-character`
- `E5-no-lexical`, `E5-no-semantic`, `E5-no-character`

Splits are grouped by `group` (or the first source id) to reduce source leakage. Thresholds are
tuned on validation data only; test metrics are computed once with those thresholds. Results
are persisted in SQLite and under `backend/data/experiments/<id>/`.

## Tests

```powershell
pip install -r backend\requirements-dev.txt
python -m pytest -q backend\tests
npm run typecheck
npm run build
```

Tests use temporary databases, the hashing embedding backend, and no web provider. PDF-specific
tests are skipped when optional PDF libraries are absent.

## Methodological limitations

- Similarity scores are **not** plagiarism verdicts. They support human review.
- The hashing fallback is not a trained multilingual semantic model; cross-lingual paraphrases
  may be under-detected. Results always label the backend used.
- Adaptive fusion coefficients are a transparent prior, not a validated optimum. Tune them on a
  validation split before making research claims.
- Local mode only checks documents in the reference library. Absence of a match does not prove
  originality.
- Internet discovery is optional and best-effort. It respects robots.txt when available but never
  claims full-internet coverage.
- PDF extraction quality depends on the optional PDF library and the source document.
- Research metrics apply only to the uploaded dataset and completed experiment shown; no values
  are invented for missing experiments.

## Repository layout

```text
backend/app/
  main.py, api.py, schemas.py        FastAPI app and routes
  config.py, database.py             Settings and SQLite persistence
  languages.py, preprocessing.py     Language handling, normalization, chunking
  documents.py, embeddings.py        Extraction/ingestion and embedding providers
  similarity/                        Lexical, sequence, semantic, fusion
  retrieval.py, matching.py          BM25/vector retrieval and passage matching
  websearch.py, pipeline.py          Optional web discovery and analysis orchestration
  research/                          Datasets, metrics, runner, reporting, routes
backend/tests/                       Pytest suite
src/app/page.tsx                     Single-page research UI
src/lib/api.ts                       Typed frontend API client
```
