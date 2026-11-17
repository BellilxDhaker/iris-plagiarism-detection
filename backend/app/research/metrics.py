"""Evaluation metrics implemented without hidden aggregation."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def _safe_divide(numerator: float, denominator: float) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def classification_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    threshold: float,
) -> dict:
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length.")
    n = len(labels)
    if n == 0:
        return {
            "n": 0,
            "positives": 0,
            "threshold": threshold,
            "precision": None,
            "recall": None,
            "f1": None,
            "roc_auc": None,
            "pr_auc": None,
        }
    true_positive = false_positive = false_negative = true_negative = 0
    for label, score in zip(labels, scores):
        predicted = 1 if score >= threshold else 0
        if predicted == 1 and label == 1:
            true_positive += 1
        elif predicted == 1 and label == 0:
            false_positive += 1
        elif predicted == 0 and label == 1:
            false_negative += 1
        else:
            true_negative += 1
    precision = _safe_divide(true_positive, true_positive + false_positive)
    recall = _safe_divide(true_positive, true_positive + false_negative)
    if precision is None or recall is None or precision + recall == 0:
        f1 = 0.0 if (precision is not None and recall is not None) else None
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "n": n,
        "positives": int(sum(1 for label in labels if label == 1)),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "threshold": threshold,
        "precision": _round(precision),
        "recall": _round(recall),
        "f1": _round(f1),
        "roc_auc": _round(roc_auc(labels, scores)),
        "pr_auc": _round(average_precision(labels, scores)),
    }


def best_threshold(labels: Sequence[int], scores: Sequence[float]) -> tuple[float, float | None]:
    """Tune a decision threshold on validation data by maximising F1."""

    if not labels:
        return 0.5, None
    candidates = {0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9}
    candidates.update(round(float(score), 4) for score in scores)
    best = 0.5
    best_f1: float | None = None
    for threshold in sorted(candidates):
        metrics = classification_metrics(labels, scores, threshold)
        f1 = metrics["f1"]
        if f1 is None:
            continue
        if best_f1 is None or f1 > best_f1 or (f1 == best_f1 and threshold > best):
            best, best_f1 = threshold, f1
    return best, best_f1


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    positives = [score for label, score in zip(labels, scores) if label == 1]
    negatives = [score for label, score in zip(labels, scores) if label == 0]
    if not positives or not negatives:
        return None
    ranked = sorted(zip(scores, labels), key=lambda item: item[0])
    rank_sum = 0.0
    index = 0
    while index < len(ranked):
        end = index
        while end + 1 < len(ranked) and ranked[end + 1][0] == ranked[index][0]:
            end += 1
        average_rank = (index + 1 + end + 1) / 2.0
        for position in range(index, end + 1):
            if ranked[position][1] == 1:
                rank_sum += average_rank
        index = end + 1
    count_positive = len(positives)
    count_negative = len(negatives)
    return (rank_sum - count_positive * (count_positive + 1) / 2.0) / (
        count_positive * count_negative
    )


def average_precision(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    positives = sum(1 for label in labels if label == 1)
    if positives == 0:
        return None
    ordered = sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)
    true_positive = 0
    false_positive = 0
    previous_recall = 0.0
    area = 0.0
    for score, label in ordered:
        if label == 1:
            true_positive += 1
        else:
            false_positive += 1
        recall = true_positive / positives
        precision = true_positive / (true_positive + false_positive)
        area += (recall - previous_recall) * precision
        previous_recall = recall
    return area


def retrieval_metrics(
    rankings: Sequence[Sequence[str]],
    relevant: Sequence[set[str]],
    k: int = 1,
) -> dict:
    if len(rankings) != len(relevant):
        raise ValueError("rankings and relevant sets must have the same length.")
    if not rankings:
        return {"n": 0, "precision_at_k": None, "recall_at_k": None, "mrr": None, "k": k}
    precision_values: list[float] = []
    recall_values: list[float] = []
    reciprocal_ranks: list[float] = []
    for ranking, gold in zip(rankings, relevant):
        if not gold:
            continue
        top = list(ranking[:k])
        hits = sum(1 for item in top if item in gold)
        precision_values.append(hits / max(1, len(top)))
        recall_values.append(hits / len(gold))
        reciprocal = 0.0
        for rank, item in enumerate(ranking, start=1):
            if item in gold:
                reciprocal = 1.0 / rank
                break
        reciprocal_ranks.append(reciprocal)
    if not precision_values:
        return {"n": 0, "precision_at_k": None, "recall_at_k": None, "mrr": None, "k": k}
    return {
        "n": len(precision_values),
        "k": k,
        "precision_at_k": _round(sum(precision_values) / len(precision_values)),
        "recall_at_k": _round(sum(recall_values) / len(recall_values)),
        "mrr": _round(sum(reciprocal_ranks) / len(reciprocal_ranks)),
    }


def localization_metrics(
    predicted_spans: Sequence[tuple[int, int]],
    gold_spans: Sequence[tuple[int, int]],
) -> dict:
    if not gold_spans:
        return {"n": 0, "precision": None, "recall": None, "f1": None}
    predicted = _merge_intervals(predicted_spans)
    gold = _merge_intervals(gold_spans)
    predicted_length = _interval_length(predicted)
    gold_length = _interval_length(gold)
    overlap = _intersection_length(predicted, gold)
    precision = _safe_divide(overlap, predicted_length) if predicted_length else 0.0
    recall = _safe_divide(overlap, gold_length) if gold_length else 0.0
    if precision is None or recall is None or precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "n": 1,
        "precision": _round(precision),
        "recall": _round(recall),
        "f1": _round(f1),
        "predicted_chars": predicted_length,
        "gold_chars": gold_length,
        "overlap_chars": overlap,
    }


def aggregate_metrics(rows: Sequence[dict]) -> dict:
    """Average numeric metric values across rows, keeping counts."""

    if not rows:
        return {}
    keys: set[str] = set()
    for row in rows:
        keys.update(key for key, value in row.items() if isinstance(value, (int, float)))
    aggregated: dict = {"rows": len(rows)}
    for key in keys:
        values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
        if values:
            aggregated[key] = _round(sum(values) / len(values))
    return aggregated


def _merge_intervals(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted((start, end) for start, end in spans if end > start)
    merged: list[tuple[int, int]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def _interval_length(spans: Sequence[tuple[int, int]]) -> int:
    return sum(end - start for start, end in spans)


def _intersection_length(
    first: Sequence[tuple[int, int]], second: Sequence[tuple[int, int]]
) -> int:
    total = 0
    i = j = 0
    while i < len(first) and j < len(second):
        start = max(first[i][0], second[j][0])
        end = min(first[i][1], second[j][1])
        if end > start:
            total += end - start
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return total


def _round(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return round(float(value), 6)
