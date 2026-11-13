# Iris analysis engine

Run from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
uvicorn backend.app.main:app --reload --port 8000
```

The API exposes `/health`, `/docs`, and `POST /api/v1/analyze`. The current scorer is a transparent deterministic baseline. Replace it with model-backed adapters before interpreting results as research evidence.
