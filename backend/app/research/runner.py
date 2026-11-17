"""Reproducible evaluation of E1-E5 and component ablations.

No metric is reported unless it was computed from records in the dataset.
Test metrics are produced only after thresholds are tuned on the validation
split; the test split is never used for threshold selection.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .. import database as db
from ..config import Settings, get_settings
from ..embeddings import get_embedding_provider
from ..languages import detect_language, normalize_language
from ..matching import PairScore, score_pair
from ..similarity.fusion import AdaptiveFusionConfig, FusionError, adaptive_fusion, fixed_fusion
from . import reporting
from .datasets import Dataset, DatasetRecord, DatasetError, load_dataset, split_dataset
from .metrics import (
    best_threshold,
    classification_metrics,
    localization_metrics,
    retrieval_metrics,
)

logger = logging.getLogger(__name__)

METHOD_LABELS = {
    "E1": "TF-IDF lexical similarity",
    "E2": "Character n-gram / sequence similarity",
    "E3": "Multilingual semantic similarity",
    "E4": "Fixed hybrid fusion",
    "E5": "Adaptive hybrid fusion",
}

ABLATION_LABELS = {
    "E4-no-lexical": "Fixed fusion without lexical component",
    "E4-no-semantic": "Fixed fusion without semantic component",
    "E4-no-character": "Fixed fusion without character component",
    "E5-no-lexical": "Adaptive fusion without lexical component",
    "E5-no-semantic": "Adaptive fusion without semantic component",
    "E5-no-character": "Adaptive fusion without character component",
}


@dataclass
class EvaluationConfig:
    seed: int = 13
    validation_ratio: float = 0.2
    test_ratio: float = 0.2
    run_scenarios: bool = True
    run_ablation: bool = True

    def as_dict(self) -> dict:
        return {
            "seed": self.seed,
            "validation_ratio": self.validation_ratio,
            "test_ratio": self.test_ratio,
            "run_scenarios": self.run_scenarios,
            "run_ablation": self.run_ablation,
        }


@dataclass
class RecordScore:
    record: DatasetRecord
    methods: dict[str, float] = field(default_factory=dict)
    chosen_source: dict[str, str] = field(default_factory=dict)
    rankings: dict[str, list[str]] = field(default_factory=dict)
    localization_spans: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    pair_ms: list[float] = field(default_factory=list)
    error: str | None = None


def _submitted_language(record: DatasetRecord) -> str | None:
    if record.language_pair and "-" in record.language_pair:
        candidate = normalize_language(record.language_pair.split("-")[0])
        if candidate:
            return candidate
    return detect_language(record.submitted)


def _source_language(record: DatasetRecord, source_index: int) -> str | None:
    source = record.sources[source_index]
    if source.language:
        return normalize_language(source.language) or source.language
    if record.language_pair and "-" in record.language_pair:
        candidate = normalize_language(record.language_pair.split("-")[-1])
        if candidate:
            return candidate
    return detect_language(source.text)


def _variant_scores(
    pair: PairScore, settings: Settings, average_chars: float = 0.0
) -> dict[str, float]:
    components = pair.components
    context = {
        "cross_lingual": pair.cross_lingual,
        "lexical_overlap": pair.lexical.get("overlap") or 0.0,
        "average_chars": average_chars,
    }
    scores: dict[str, float] = {
        "E1": float(components["lexical"] or 0.0),
        "E2": float(components["character"] or 0.0),
        "E4": float(pair.fixed.get("score") or 0.0),
        "E5": float(pair.adaptive.get("score") or 0.0),
    }
    if components["semantic"] is not None:
        scores["E3"] = float(components["semantic"])  # type: ignore[arg-type]

    alpha, beta, gamma = settings.fixed_weights
    ablations = {
        "E4-no-lexical": (0.0, beta, gamma),
        "E4-no-semantic": (alpha, 0.0, gamma),
        "E4-no-character": (alpha, beta, 0.0),
    }
    for name, weights in ablations.items():
        try:
            scores[name] = float(fixed_fusion(components, weights).score)
        except FusionError:
            continue
    adaptive_ablations = {
        "E5-no-lexical": {"semantic": components["semantic"], "character": components["character"]},
        "E5-no-semantic": {"lexical": components["lexical"], "character": components["character"]},
        "E5-no-character": {"lexical": components["lexical"], "semantic": components["semantic"]},
    }
    for name, available in adaptive_ablations.items():
        try:
            scores[name] = float(adaptive_fusion(available, context).score)
        except FusionError:
            continue
    return scores


def _score_record(record: DatasetRecord, provider, settings: Settings) -> RecordScore:
    result = RecordScore(record=record)
    submitted_language = _submitted_language(record)
    best: dict[str, float] = {}
    chosen: dict[str, str] = {}
    per_source: dict[str, dict[str, float]] = {}
    for index, source in enumerate(record.sources):
        try:
            pair = score_pair(
                record.submitted,
                source.text,
                submitted_language,
                _source_language(record, index),
                provider,
                settings=settings,
            )
        except Exception as exc:
            logger.warning("Skipping source %s in %s: %s", source.id, record.id, exc)
            continue
        result.pair_ms.append(pair.processing_ms)
        scores = _variant_scores(pair, settings, (len(record.submitted) + len(source.text)) / 2.0)
        per_source[source.id] = scores
        for method, score in scores.items():
            if method not in best or score > best[method]:
                best[method] = score
                chosen[method] = source.id
    result.methods = best
    result.chosen_source = chosen
    for method in best:
        result.rankings[method] = [
            source_id
            for source_id, _ in sorted(
                ((source_id, scores.get(method, -1.0)) for source_id, scores in per_source.items()),
                key=lambda item: item[1],
                reverse=True,
            )
        ]
    if not result.methods:
        result.error = "No source could be scored."
    else:
        result.localization_spans["E5"] = _predicted_spans(record, chosen.get("E5"))
    return result


def _predicted_spans(record: DatasetRecord, source_id: str | None) -> list[tuple[int, int]]:
    if not source_id:
        return []
    source = next((item for item in record.sources if item.id == source_id), None)
    if source is None:
        return []
    matcher = SequenceMatcher(None, record.submitted, source.text, autojunk=False)
    return [
        (block.a, block.a + block.size)
        for block in matcher.get_matching_blocks()
        if block.size >= 8
    ]


def _gold_relevant(record: DatasetRecord) -> set[str]:
    annotated = {annotation.source_id for annotation in record.annotations}
    if annotated:
        return annotated
    if record.label == 1:
        return {source.id for source in record.sources}
    return set()


def _gold_spans(record: DatasetRecord, source_id: str | None) -> list[tuple[int, int]]:
    annotations = record.annotations
    if source_id:
        filtered = [item for item in annotations if item.source_id == source_id]
        if filtered:
            annotations = filtered
    return [annotation.submitted_span for annotation in annotations]


def _records_by(records: Sequence[RecordScore], key: Callable[[RecordScore], str | None]) -> dict[str, list[RecordScore]]:
    grouped: dict[str, list[RecordScore]] = {}
    for record in records:
        value = key(record)
        if not value or record.error:
            continue
        grouped.setdefault(value, []).append(record)
    return grouped


def _thresholds(
    validation: Sequence[RecordScore], methods: Sequence[str]
) -> dict[str, tuple[float, str]]:
    thresholds: dict[str, tuple[float, str]] = {}
    for method in methods:
        labels = [record.record.label for record in validation if method in record.methods]
        scores = [record.methods[method] for record in validation if method in record.methods]
        if not labels:
            thresholds[method] = (0.5, "no validation samples")
            continue
        threshold, _ = best_threshold(labels, scores)
        note = "tuned on validation split"
        if len(set(labels)) < 2:
            note = "validation split contains a single class; default 0.5 used"
        thresholds[method] = (threshold, note)
    return thresholds


def _method_metrics(
    records: Sequence[RecordScore], method: str, threshold: float
) -> dict:
    labels = [record.record.label for record in records if method in record.methods]
    scores = [record.methods[method] for record in records if method in record.methods]
    return classification_metrics(labels, scores, threshold)


def _localization(
    records: Sequence[RecordScore], method: str
) -> dict:
    total_predicted = total_gold = total_overlap = 0
    predicted_all: list[tuple[int, int]] = []
    gold_all: list[tuple[int, int]] = []
    count = 0
    for record in records:
        if record.record.label != 1 or not record.record.annotations:
            continue
        predicted = record.localization_spans.get(method) or []
        gold = _gold_spans(record.record, record.chosen_source.get(method))
        metrics = localization_metrics(predicted, gold)
        total_predicted += metrics.get("predicted_chars") or 0
        total_gold += metrics.get("gold_chars") or 0
        total_overlap += metrics.get("overlap_chars") or 0
        count += 1
    if count == 0:
        return {"n": 0, "precision": None, "recall": None, "f1": None}
    precision = total_overlap / total_predicted if total_predicted else 0.0
    recall = total_overlap / total_gold if total_gold else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "n": count,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "predicted_chars": total_predicted,
        "gold_chars": total_gold,
        "overlap_chars": total_overlap,
    }


def _retrieval(records: Sequence[RecordScore], method: str, k: int) -> dict:
    rankings: list[list[str]] = []
    relevant: list[set[str]] = []
    for record in records:
        if record.error or method not in record.rankings:
            continue
        gold = _gold_relevant(record.record)
        if len(record.record.sources) < 2 or not gold:
            continue
        rankings.append(record.rankings[method])
        relevant.append(gold)
    return retrieval_metrics(rankings, relevant, k=k)


def run_evaluation(
    dataset: Dataset,
    *,
    provider=None,
    settings: Settings | None = None,
    config: EvaluationConfig | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    config = config or EvaluationConfig()
    provider = provider or get_embedding_provider(settings)
    started = time.perf_counter()

    splits = split_dataset(
        dataset.records,
        seed=config.seed,
        validation_ratio=config.validation_ratio,
        test_ratio=config.test_ratio,
    )
    scored: dict[str, list[RecordScore]] = {}
    for split_name in ("train", "validation", "test"):
        if progress:
            progress(f"Scoring {split_name} split")
        scored[split_name] = [_score_record(record, provider, settings) for record in splits[split_name]]

    methods = list(METHOD_LABELS)
    thresholds = _thresholds(scored["validation"], methods)
    results: dict[str, Any] = {
        "dataset": {
            "name": dataset.name,
            "path": str(dataset.path),
            "meta": dataset.meta,
        },
        "config": {
            **config.as_dict(),
            "embedding_backend": provider.backend,
            "embedding_model": provider.model_name,
            "fixed_weights": {
                "lexical": settings.fixed_weights[0],
                "semantic": settings.fixed_weights[1],
                "character": settings.fixed_weights[2],
            },
            "passage_threshold": settings.passage_threshold,
        },
        "splits": splits["groups"],
        "methods": {},
        "ablation": {},
        "efficiency": {},
        "notes": [],
        "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    test_records = scored["test"]
    for method in methods:
        threshold, note = thresholds[method]
        metrics = _method_metrics(test_records, method, threshold)
        metrics["retrieval_at_1"] = _retrieval(test_records, method, 1)
        metrics["retrieval_at_5"] = _retrieval(test_records, method, 5)
        if method == "E5":
            metrics["localization"] = _localization(test_records, method)
        results["methods"][method] = {
            "label": METHOD_LABELS[method],
            "threshold": threshold,
            "threshold_note": note,
            "test": metrics,
            "by_scenario": {},
            "by_language": {},
        }
        if config.run_scenarios:
            for scenario, group in _records_by(test_records, lambda item: item.record.scenario).items():
                if len(group) < 2:
                    continue
                scenario_metrics = _method_metrics(group, method, threshold)
                results["methods"][method]["by_scenario"][scenario] = scenario_metrics
            for language, group in _records_by(
                test_records,
                lambda item: item.record.language_pair
                or next((source.language for source in item.record.sources if source.language), None),
            ).items():
                if len(group) < 2:
                    continue
                results["methods"][method]["by_language"][language] = _method_metrics(
                    group, method, threshold
                )

    if config.run_ablation:
        for method in ABLATION_LABELS:
            if not any(method in record.methods for record in scored["validation"]):
                results["ablation"][method] = {
                    "label": ABLATION_LABELS[method],
                    "available": False,
                    "reason": "No validation samples produced this variant.",
                }
                continue
            threshold, note = _thresholds(scored["validation"], [method]).get(
                method, (0.5, "default")
            )
            results["ablation"][method] = {
                "label": ABLATION_LABELS[method],
                "available": True,
                "threshold": threshold,
                "threshold_note": note,
                "test": _method_metrics(test_records, method, threshold),
            }
    else:
        results["notes"].append("Ablation study was not requested for this experiment.")

    pair_times = [
        value
        for split in scored.values()
        for record in split
        for value in record.pair_ms
    ]
    results["efficiency"] = {
        "mean_pair_ms": round(sum(pair_times) / len(pair_times), 4) if pair_times else None,
        "total_evaluation_ms": round((time.perf_counter() - started) * 1000.0, 3),
        "pair_comparisons": len(pair_times),
        "test_records": len(test_records),
        "validation_records": len(scored["validation"]),
    }

    results["records"] = {
        split: [
            {
                "id": record.record.id,
                "label": record.record.label,
                "scenario": record.record.scenario,
                "language_pair": record.record.language_pair,
                "methods": {key: round(value, 6) for key, value in record.methods.items()},
                "chosen_source": record.chosen_source,
                "error": record.error,
            }
            for record in records
        ]
        for split, records in scored.items()
    }
    results["thresholds"] = {
        method: {"value": value, "note": note} for method, (value, note) in thresholds.items()
    }
    return results


def _save_results(
    experiment_id: str,
    results: dict[str, Any],
    settings: Settings,
) -> None:
    for method, payload in results["methods"].items():
        db.save_experiment_result(
            experiment_id,
            method=method,
            dataset=results["dataset"]["name"],
            split="test",
            language=None,
            scenario=None,
            metrics={"label": payload["label"], "threshold": payload["threshold"], **payload["test"]},
        )
        for scenario, metrics in payload.get("by_scenario", {}).items():
            db.save_experiment_result(
                experiment_id,
                method=method,
                dataset=results["dataset"]["name"],
                split="test",
                language=None,
                scenario=scenario,
                metrics=metrics,
            )
        for language, metrics in payload.get("by_language", {}).items():
            db.save_experiment_result(
                experiment_id,
                method=method,
                dataset=results["dataset"]["name"],
                split="test",
                language=language,
                scenario=None,
                metrics=metrics,
            )
    for method, payload in results.get("ablation", {}).items():
        if not payload.get("available"):
            continue
        db.save_experiment_result(
            experiment_id,
            method=method,
            dataset=results["dataset"]["name"],
            split="test",
            language=None,
            scenario=None,
            metrics={"label": payload["label"], **payload["test"]},
        )

    experiment_dir = settings.experiments_dir / experiment_id
    experiment_dir.mkdir(parents=True, exist_ok=True)
    (experiment_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (experiment_dir / "config.json").write_text(
        json.dumps(results["config"], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (experiment_dir / "splits.json").write_text(
        json.dumps(results["splits"], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    reporting.write_comparison_csv(experiment_dir / "comparison.csv", results)


def execute_experiment(experiment_id: str, provider=None) -> None:
    """Load, run, and persist an experiment identified by its database id."""

    experiment = db.get_experiment(experiment_id)
    if not experiment:
        logger.error("Experiment %s does not exist", experiment_id)
        return
    settings = get_settings()
    db.update_experiment(experiment_id, status="processing", started=True, error="")
    try:
        if not experiment.get("dataset_path"):
            raise DatasetError("No dataset path was provided for this experiment.")
        dataset = load_dataset(experiment["dataset_path"])
        config_payload = experiment.get("config") or {}
        config = EvaluationConfig(
            seed=int(config_payload.get("seed", 13)),
            validation_ratio=float(config_payload.get("validation_ratio", 0.2)),
            test_ratio=float(config_payload.get("test_ratio", 0.2)),
            run_scenarios=bool(config_payload.get("run_scenarios", True)),
            run_ablation=bool(config_payload.get("run_ablation", True)),
        )
        results = run_evaluation(
            dataset,
            provider=provider,
            settings=settings,
            config=config,
            progress=lambda message: logger.info("Experiment %s: %s", experiment_id, message),
        )
        _save_results(experiment_id, results, settings)
        db.update_experiment(experiment_id, status="completed", finished=True, error="")
    except Exception as exc:
        logger.exception("Experiment %s failed", experiment_id)
        db.update_experiment(
            experiment_id,
            status="failed",
            error=str(exc)[:2000],
            finished=True,
        )


def main() -> None:  # pragma: no cover - CLI convenience
    import argparse

    parser = argparse.ArgumentParser(description="Run a reproducible Iris evaluation experiment.")
    parser.add_argument("--dataset", required=True, help="Path to a JSONL or JSON dataset.")
    parser.add_argument("--name", default=None, help="Experiment name.")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--no-ablation", action="store_true")
    parser.add_argument("--output", default=None, help="Optional results JSON path.")
    args = parser.parse_args()

    db.init_db()
    experiment = db.create_experiment(
        name=args.name or Path(args.dataset).stem,
        dataset_name=Path(args.dataset).stem,
        dataset_path=str(Path(args.dataset).resolve()),
        config={
            "seed": args.seed,
            "validation_ratio": args.validation_ratio,
            "test_ratio": args.test_ratio,
            "run_ablation": not args.no_ablation,
        },
    )
    execute_experiment(experiment["id"])
    stored = db.get_experiment(experiment["id"])
    print(json.dumps(stored, indent=2))
    if stored and stored.get("status") == "failed":
        raise SystemExit(1)
    if args.output:
        results = db.get_experiment_results(experiment["id"])
        Path(args.output).write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":  # pragma: no cover
    main()
