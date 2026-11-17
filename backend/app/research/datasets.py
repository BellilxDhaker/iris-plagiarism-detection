"""Dataset loading and leakage-aware splitting.

Expected JSONL schema (one object per line, or a JSON array of objects)::

    {
      "id": "record-1",
      "group": "source-family-7",          # optional, used for leakage-safe splits
      "submitted": "text under investigation",
      "label": 1,
      "scenario": "direct|light|paraphrase|cross_lingual|multi_source",
      "language_pair": "en-fr",
      "sources": [
        {"id": "src-1", "text": "...", "language": "fr", "url": null}
      ],
      "annotations": [
        {"submitted_span": [0, 120], "source_id": "src-1", "source_span": [10, 130]}
      ]
    }

This module does not download or invent datasets.  Convert external corpora into
this schema after verifying their licence and permitted use.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class DatasetError(ValueError):
    """Raised when a dataset cannot be loaded or split safely."""


@dataclass
class SourceDocument:
    id: str
    text: str
    language: str | None = None
    url: str | None = None


@dataclass
class Annotation:
    submitted_span: tuple[int, int]
    source_id: str
    source_span: tuple[int, int] | None = None


@dataclass
class DatasetRecord:
    id: str
    submitted: str
    sources: list[SourceDocument]
    label: int
    scenario: str | None = None
    language_pair: str | None = None
    group: str | None = None
    annotations: list[Annotation] = field(default_factory=list)

    @property
    def split_group(self) -> str:
        if self.group:
            return self.group
        if self.sources:
            return self.sources[0].id
        return self.id


@dataclass
class Dataset:
    name: str
    path: Path
    records: list[DatasetRecord]
    meta: dict[str, Any] = field(default_factory=dict)


def _span(value: Any, context: str) -> tuple[int, int]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(item, int) for item in value)
        or value[0] < 0
        or value[1] < value[0]
    ):
        raise DatasetError(f"{context}: span must be [start, end] with 0 <= start <= end.")
    return (int(value[0]), int(value[1]))


def _parse_record(payload: Any, context: str) -> DatasetRecord:
    if not isinstance(payload, dict):
        raise DatasetError(f"{context}: record must be a JSON object.")
    record_id = payload.get("id")
    if not isinstance(record_id, str) or not record_id.strip():
        raise DatasetError(f"{context}: 'id' is required.")
    submitted = payload.get("submitted")
    if not isinstance(submitted, str) or not submitted.strip():
        raise DatasetError(f"{context}: 'submitted' text is required.")
    sources_payload = payload.get("sources")
    if not isinstance(sources_payload, list) or not sources_payload:
        raise DatasetError(f"{context}: at least one source is required.")
    sources: list[SourceDocument] = []
    for index, source in enumerate(sources_payload):
        if not isinstance(source, dict):
            raise DatasetError(f"{context}: source {index} must be an object.")
        source_id = source.get("id")
        source_text = source.get("text")
        if not isinstance(source_id, str) or not source_id.strip():
            raise DatasetError(f"{context}: source {index} needs an 'id'.")
        if not isinstance(source_text, str) or not source_text.strip():
            raise DatasetError(f"{context}: source {index} needs 'text'.")
        sources.append(
            SourceDocument(
                id=source_id,
                text=source_text,
                language=source.get("language"),
                url=source.get("url"),
            )
        )
    label = payload.get("label", 0)
    if label not in (0, 1, True, False):
        raise DatasetError(f"{context}: 'label' must be 0 or 1.")
    annotations: list[Annotation] = []
    for annotation in payload.get("annotations") or []:
        if not isinstance(annotation, dict):
            raise DatasetError(f"{context}: annotation must be an object.")
        annotations.append(
            Annotation(
                submitted_span=_span(annotation.get("submitted_span"), context),
                source_id=str(annotation.get("source_id") or sources[0].id),
                source_span=(
                    _span(annotation["source_span"], context)
                    if annotation.get("source_span") is not None
                    else None
                ),
            )
        )
    return DatasetRecord(
        id=record_id,
        submitted=submitted,
        sources=sources,
        label=int(label),
        scenario=payload.get("scenario") or None,
        language_pair=payload.get("language_pair") or None,
        group=payload.get("group") or None,
        annotations=annotations,
    )


def load_dataset(path: str | Path) -> Dataset:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise DatasetError(f"Dataset file not found: {dataset_path}")
    if not dataset_path.is_file():
        raise DatasetError(f"Dataset path is not a file: {dataset_path}")
    text = dataset_path.read_text(encoding="utf-8-sig")
    stripped = text.lstrip()
    if not stripped:
        raise DatasetError("Dataset file is empty.")
    payloads: list[Any] = []
    if stripped.startswith("["):
        try:
            payloads = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"Invalid JSON dataset: {exc}") from exc
        if not isinstance(payloads, list):
            raise DatasetError("JSON dataset must be an array of records.")
    else:
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                payloads.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DatasetError(f"Line {line_number}: invalid JSON ({exc.msg}).") from exc
    if not payloads:
        raise DatasetError("Dataset contains no records.")
    records: list[DatasetRecord] = []
    for index, payload in enumerate(payloads, start=1):
        records.append(_parse_record(payload, f"record {index}"))
    scenarios: dict[str, int] = {}
    languages: dict[str, int] = {}
    for record in records:
        key = record.scenario or "unspecified"
        scenarios[key] = scenarios.get(key, 0) + 1
        language = record.language_pair or next(
            (source.language for source in record.sources if source.language), "unspecified"
        )
        languages[language] = languages.get(language, 0) + 1
    return Dataset(
        name=dataset_path.stem,
        path=dataset_path,
        records=records,
        meta={
            "records": len(records),
            "positives": sum(record.label for record in records),
            "scenarios": scenarios,
            "languages": languages,
        },
    )


def split_dataset(
    records: list[DatasetRecord],
    *,
    seed: int = 13,
    validation_ratio: float = 0.2,
    test_ratio: float = 0.2,
) -> dict[str, Any]:
    """Group-aware train/validation/test split to prevent source leakage."""

    if len(records) < 3:
        raise DatasetError("At least three records (in distinct groups) are required for evaluation.")
    groups: dict[str, list[DatasetRecord]] = {}
    for record in records:
        groups.setdefault(record.split_group, []).append(record)
    keys = sorted(groups)
    if len(keys) < 3:
        raise DatasetError(
            "At least three distinct groups are required for leakage-safe train/validation/test splits."
        )
    random.Random(seed).shuffle(keys)
    count = len(keys)
    validation_count = max(1, round(count * validation_ratio))
    test_count = max(1, round(count * test_ratio))
    while validation_count + test_count >= count:
        if validation_count > test_count:
            validation_count -= 1
        else:
            test_count -= 1
    train_keys = keys[: count - validation_count - test_count]
    validation_keys = keys[count - validation_count - test_count : count - test_count]
    test_keys = keys[count - test_count :]

    def flatten(group_keys: list[str]) -> list[DatasetRecord]:
        return [record for key in group_keys for record in groups[key]]

    return {
        "train": flatten(train_keys),
        "validation": flatten(validation_keys),
        "test": flatten(test_keys),
        "groups": {
            "train": train_keys,
            "validation": validation_keys,
            "test": test_keys,
        },
        "seed": seed,
    }
