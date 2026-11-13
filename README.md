# Iris — Multilingual Plagiarism Detector

Research-oriented starter implementation for **Adaptive Multilingual Hybrid Similarity Fusion**. The project contains a Next.js App Router frontend and a FastAPI backend with a documented analysis contract.

## Run locally

Frontend:

```powershell
npm install
npm run dev
```

Backend (separate terminal):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
uvicorn backend.app.main:app --reload --port 8000
```

Open `http://localhost:3000`. Set `NEXT_PUBLIC_API_URL` if the API is hosted elsewhere.

## Research extension points

- Replace `score_text` with calibrated lexical, semantic, and translation-aware model adapters.
- Add SQLite document storage and a FAISS/BM25 index behind the local mode.
- Add a rate-limited search and extraction adapter for the internet mode.
- Preserve the evidence and limitations fields: similarity is evidence for review, not proof of plagiarism.
