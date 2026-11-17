import json
from pathlib import Path

import pytest

from backend.app.config import get_settings
from backend.app.embeddings import get_embedding_provider
from backend.app.research.datasets import DatasetError, load_dataset, split_dataset
from backend.app.research.metrics import (
    best_threshold,
    classification_metrics,
    localization_metrics,
    retrieval_metrics,
)
from backend.app.research.runner import EvaluationConfig, run_evaluation


def _record(index: int, positive: bool) -> dict:
    shared = (
        "Adaptive multilingual plagiarism detection compares passages and combines "
        "lexical, semantic, and character evidence for human review."
    )
    if positive:
        submitted = shared + f" Record {index} copies the source passage almost verbatim."
        source = shared + f" Record {index} copies the source passage almost verbatim."
        annotations = [
            {
                "submitted_span": [0, len(shared)],
                "source_id": f"s{index}",
                "source_span": [0, len(shared)],
            }
        ]
        scenario = "direct"
    else:
        submitted = (
            f"Record {index} discusses unrelated scheduling, logistics, and travel "
            "arrangements for an academic conference."
        )
        source = (
            f"Record {index} explains how to bake bread with flour, water, yeast, "
            "and salt in a domestic oven."
        )
        annotations = []
        scenario = "none"
    return {
        "id": f"r{index}",
        "group": f"g{index}",
        "submitted": submitted,
        "label": 1 if positive else 0,
        "scenario": scenario,
        "language_pair": "en-en",
        "sources": [{"id": f"s{index}", "text": source, "language": "en"}],
        "annotations": annotations,
    }


@pytest.fixture
def dataset_path(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.jsonl"
    rows = [_record(index, index % 2 == 0) for index in range(12)]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def test_dataset_loading_and_grouped_split(dataset_path):
    dataset = load_dataset(dataset_path)
    assert len(dataset.records) == 12
    assert dataset.meta["positives"] == 6

    split = split_dataset(dataset.records, seed=7)
    groups = split["groups"]
    assert set(groups) == {"train", "validation", "test"}
    assert groups["train"] and groups["validation"] and groups["test"]
    assert not (set(groups["train"]) & set(groups["validation"]))
    assert not (set(groups["train"]) & set(groups["test"]))
    assert not (set(groups["validation"]) & set(groups["test"]))
    assert len(split["train"]) + len(split["validation"]) + len(split["test"]) == 12


def test_dataset_rejects_invalid_records(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text(json.dumps({"id": "r1", "sources": []}), encoding="utf-8")
    with pytest.raises(DatasetError):
        load_dataset(path)


def test_classification_threshold_and_retrieval_metrics():
    labels = [1, 1, 0, 0]
    scores = [0.9, 0.8, 0.2, 0.1]
    metrics = classification_metrics(labels, scores, 0.5)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0

    threshold, f1 = best_threshold(labels, scores)
    assert 0.1 < threshold <= 0.9
    assert f1 == 1.0

    retrieval = retrieval_metrics([["a", "b"], ["c", "d"]], [{"b"}, {"d"}], k=2)
    assert retrieval["precision_at_k"] == 0.5
    assert retrieval["recall_at_k"] == 1.0
    assert retrieval["mrr"] == pytest.approx(0.5)


def test_localization_metrics_uses_character_overlap():
    metrics = localization_metrics([(0, 10), (20, 30)], [(5, 15)])
    assert metrics["gold_chars"] == 10
    assert metrics["predicted_chars"] == 20
    assert metrics["overlap_chars"] == 5
    assert metrics["precision"] == 0.25
    assert metrics["recall"] == 0.5


def test_runner_produces_method_and_ablation_metrics(dataset_path):
    settings = get_settings()
    provider = get_embedding_provider(settings)
    results = run_evaluation(
        load_dataset(dataset_path),
        provider=provider,
        settings=settings,
        config=EvaluationConfig(run_scenarios=True, run_ablation=True),
    )
    assert set(results["methods"]) == {"E1", "E2", "E3", "E4", "E5"}
    for payload in results["methods"].values():
        assert "test" in payload
        assert "threshold" in payload
        assert payload["test"]["n"] >= 1
    assert any(payload.get("available") for payload in results["ablation"].values())
    assert results["efficiency"]["pair_comparisons"] > 0
    assert results["records"]["test"]
    assert all(item["methods"] for item in results["records"]["test"])


def test_research_experiment_endpoint_runs_synchronously(client, dataset_path):
    with dataset_path.open("rb") as handle:
        response = client.post(
            "/api/research/experiments",
            files={"dataset": ("synthetic.jsonl", handle, "application/jsonl")},
            data={
                "name": "synthetic smoke",
                "sync": "true",
                "run_ablation": "true",
            },
        )
    assert response.status_code == 202, response.text
    payload = response.json()
    assert payload["status"] == "completed", payload.get("error")
    assert payload["results"]

    metrics = client.get("/api/research/metrics").json()
    assert metrics["available"] is True
    assert "E5" in metrics["methods"]

    comparison = client.get("/api/research/comparison")
    assert comparison.status_code == 200
    assert comparison.json()["items"]
