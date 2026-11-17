"""Reporting helpers.

Reports only serialise values that were actually produced by an experiment.
Missing experiments, missing metrics, and failed runs are explicitly labelled
rather than replaced with fabricated numbers.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

from .. import database as db
from ..config import get_settings


CSV_FIELDS = [
    "method",
    "label",
    "dataset",
    "scenario",
    "language",
    "n",
    "positives",
    "threshold",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "precision_at_1",
    "recall_at_1",
    "mrr",
]


def _flatten(metrics: dict[str, Any]) -> dict[str, Any]:
    retrieval_1 = metrics.get("retrieval_at_1") or {}
    return {
        "n": metrics.get("n"),
        "positives": metrics.get("positives"),
        "threshold": metrics.get("threshold"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1": metrics.get("f1"),
        "roc_auc": metrics.get("roc_auc"),
        "pr_auc": metrics.get("pr_auc"),
        "precision_at_1": retrieval_1.get("precision_at_k"),
        "recall_at_1": retrieval_1.get("recall_at_k"),
        "mrr": retrieval_1.get("mrr"),
    }


def write_comparison_csv(path: Path, results: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for method, payload in results.get("methods", {}).items():
        rows.append(
            {
                "method": method,
                "label": payload.get("label"),
                "dataset": results.get("dataset", {}).get("name"),
                "scenario": "ALL",
                "language": "ALL",
                **_flatten(payload.get("test", {})),
            }
        )
        for scenario, metrics in payload.get("by_scenario", {}).items():
            rows.append(
                {
                    "method": method,
                    "label": payload.get("label"),
                    "dataset": results.get("dataset", {}).get("name"),
                    "scenario": scenario,
                    "language": "ALL",
                    **_flatten(metrics),
                }
            )
        for language, metrics in payload.get("by_language", {}).items():
            rows.append(
                {
                    "method": method,
                    "label": payload.get("label"),
                    "dataset": results.get("dataset", {}).get("name"),
                    "scenario": "ALL",
                    "language": language,
                    **_flatten(metrics),
                }
            )
    for method, payload in results.get("ablation", {}).items():
        if not payload.get("available"):
            continue
        rows.append(
            {
                "method": method,
                "label": payload.get("label"),
                "dataset": results.get("dataset", {}).get("name"),
                "scenario": "ABLATION",
                "language": "ALL",
                **_flatten(payload.get("test", {})),
            }
        )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in CSV_FIELDS})


def _latest_completed(experiments: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    for experiment in experiments:
        if experiment.get("status") == "completed":
            return experiment
    return None


def research_payload() -> dict[str, Any]:
    experiments, total = db.list_experiments(limit=100, offset=0)
    completed = _latest_completed(experiments)
    payload: dict[str, Any] = {
        "available": completed is not None,
        "experiments": experiments,
        "experiment_total": total,
        "selected_experiment_id": completed["id"] if completed else None,
        "methods": {},
        "by_language": [],
        "by_scenario": [],
        "ablation": [],
        "efficiency": {},
        "message": None,
    }
    if not completed:
        if any(experiment.get("status") == "failed" for experiment in experiments):
            payload["message"] = (
                "Experiments exist but none completed successfully. Inspect the experiment "
                "error field; no research metrics are available."
            )
        else:
            payload["message"] = (
                "No completed experiments are available. Upload a dataset and run an "
                "experiment from the research page or CLI. No metrics are fabricated."
            )
        return payload

    rows = db.get_experiment_results(completed["id"])
    for row in rows:
        method = row["method"]
        metrics = row.get("metrics", {})
        entry = {
            "dataset": row.get("dataset"),
            "language": row.get("language"),
            "scenario": row.get("scenario"),
            "metrics": metrics,
            "created_at": row.get("created_at"),
        }
        if row.get("language"):
            payload["by_language"].append({"method": method, **entry})
        elif row.get("scenario"):
            payload["by_scenario"].append({"method": method, **entry})
        elif method.startswith("E4-") or method.startswith("E5-"):
            payload["ablation"].append({"method": method, **entry})
        else:
            payload["methods"][method] = entry

    artifact = get_settings().experiments_dir / completed["id"] / "results.json"
    if artifact.exists():
        try:
            results = json.loads(artifact.read_text(encoding="utf-8"))
            payload["efficiency"] = results.get("efficiency", {})
            payload["config"] = results.get("config", {})
            payload["dataset"] = results.get("dataset", {})
            payload["splits"] = results.get("splits", {})
            payload["thresholds"] = results.get("thresholds", {})
            payload["notes"] = results.get("notes", [])
        except (OSError, json.JSONDecodeError):
            payload["efficiency"] = {}
    return payload


def comparison_rows() -> list[dict[str, Any]]:
    payload = research_payload()
    rows: list[dict[str, Any]] = []
    for method, entry in sorted(payload.get("methods", {}).items()):
        metrics = entry.get("metrics", {})
        rows.append(
            {
                "method": method,
                "label": metrics.get("label") or method,
                "dataset": entry.get("dataset"),
                "threshold": metrics.get("threshold"),
                **_flatten(metrics),
            }
        )
    for entry in payload.get("ablation", []):
        metrics = entry.get("metrics", {})
        rows.append(
            {
                "method": entry["method"],
                "label": metrics.get("label") or entry["method"],
                "dataset": entry.get("dataset"),
                "threshold": metrics.get("threshold"),
                **_flatten(metrics),
            }
        )
    return rows
