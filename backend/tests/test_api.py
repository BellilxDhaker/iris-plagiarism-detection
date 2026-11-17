def _submit_text(client, text: str, *, mode: str = "local", language: str = "en"):
    return client.post(
        "/api/analysis",
        files={"file": ("submitted.txt", text.encode("utf-8"), "text/plain")},
        data={"mode": mode, "language": language},
    )


def test_health_reports_backend_configuration(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["embedding_backend"] == "hashing"
    assert payload["search_provider"] == "none"


def test_library_and_analysis_round_trip(client):
    reference = (
        "Machine learning models can detect plagiarism across languages. "
        "The system compares passages and reports evidence for human review. "
        "Retrieval combines lexical and semantic signals for transparent results."
    )
    uploaded = client.post(
        "/api/documents",
        files={"file": ("reference.txt", reference.encode("utf-8"), "text/plain")},
        data={"language": "en"},
    )
    assert uploaded.status_code == 201
    document = uploaded.json()["document"]
    assert document["chunk_count"] >= 1

    documents = client.get("/api/documents?limit=10")
    assert documents.status_code == 200
    assert documents.json()["total"] == 1
    assert documents.json()["items"][0]["id"] == document["id"]

    created = _submit_text(client, reference + " A final added sentence appears here.")
    assert created.status_code == 202
    payload = created.json()
    assert payload["mode"] == "local"
    assert payload["duplicate_document"] is False

    detail = client.get(f"/api/analysis/{payload['id']}")
    assert detail.status_code == 200
    analysis = detail.json()
    assert analysis["status"] == "completed"
    assert analysis["stats"]["source_count"] == 1
    assert analysis["stats"]["match_count"] >= 1
    assert analysis["results"][0]["matches"]

    progress = client.get(f"/api/analysis/{payload['id']}/progress")
    assert progress.json()["status"] == "completed"
    assert progress.json()["progress"] == 100

    history = client.get("/api/analysis?limit=10")
    assert history.status_code == 200
    assert history.json()["total"] == 1

    assert client.delete(f"/api/documents/{document['id']}").status_code == 200
    assert client.delete(f"/api/analysis/{payload['id']}").status_code == 200
    assert client.get(f"/api/analysis/{payload['id']}").status_code == 404


def test_analysis_accepts_text_form_field(client):
    response = client.post(
        "/api/analysis",
        data={
            "text": "This submitted passage is long enough to run through the local analysis pipeline.",
            "mode": "local",
            "language": "auto",
            "options": '{"passage_threshold": 0.2}',
        },
    )
    assert response.status_code == 202
    analysis_id = response.json()["id"]
    detail = client.get(f"/api/analysis/{analysis_id}").json()
    assert detail["status"] == "completed"
    assert detail["stats"]["thresholds"]["passage"] == 0.2


def test_analysis_validation_errors(client):
    assert client.post("/api/analysis", data={"text": "too short", "mode": "local"}).status_code == 422
    assert client.post(
        "/api/analysis", data={"text": "x" * 30, "mode": "unknown"}
    ).status_code == 422
    assert client.post(
        "/api/analysis",
        files={"file": ("malware.exe", b"not a document", "application/octet-stream")},
        data={"mode": "local"},
    ).status_code == 422
    assert client.post(
        "/api/analysis",
        data={"text": "x" * 30, "mode": "local", "options": "{not json"},
    ).status_code == 422
    assert client.post(
        "/api/analysis",
        data={"text": "x" * 30, "mode": "local", "language": "de"},
    ).status_code == 422


def test_document_patch_and_missing_resources(client):
    uploaded = client.post(
        "/api/documents",
        files={"file": ("notes.txt", b"Reference notes about lexical similarity and review.", "text/plain")},
    )
    document_id = uploaded.json()["document"]["id"]
    patched = client.patch(f"/api/documents/{document_id}", json={"name": "Renamed notes"})
    assert patched.status_code == 200
    assert patched.json()["name"] == "Renamed notes"
    assert client.patch("/api/documents/missing", json={"name": "x"}).status_code == 404
    assert client.get("/api/documents/missing").status_code == 404
    assert client.delete("/api/documents/missing").status_code == 404
    assert client.get("/api/analysis/missing").status_code == 404


def test_research_metrics_is_explicit_when_no_experiment_exists(client):
    response = client.get("/api/research/metrics")
    assert response.status_code == 200
    payload = response.json()
    assert payload["available"] is False
    assert payload["methods"] == {}
    assert "No completed experiments" in payload["message"]
