import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep import-time application setup away from the repository data directory.
os.environ.setdefault("IRIS_DATA_DIR", tempfile.mkdtemp(prefix="iris-test-bootstrap-"))
os.environ.setdefault("IRIS_EMBEDDING_BACKEND", "hashing")
os.environ.setdefault("IRIS_WEB_PROVIDER", "none")


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("IRIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("IRIS_EMBEDDING_BACKEND", "hashing")
    monkeypatch.setenv("IRIS_WEB_PROVIDER", "none")
    monkeypatch.setenv("IRIS_ALLOW_SYNC_EXPERIMENTS", "true")

    from backend.app import database as db
    from backend.app.config import reset_settings_cache
    from backend.app.embeddings import reset_embedding_provider_cache
    from backend.app.retrieval import get_local_index

    reset_settings_cache()
    reset_embedding_provider_cache()
    db.init_db()
    get_local_index().invalidate()
    yield
    reset_settings_cache()
    reset_embedding_provider_cache()
    get_local_index().invalidate()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from backend.app.main import app

    with TestClient(app) as test_client:
        yield test_client
