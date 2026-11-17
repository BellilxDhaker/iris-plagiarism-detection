"""Research API endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile

from .. import database as db
from ..config import get_settings
from ..documents import safe_filename
from . import reporting
from .datasets import DatasetError, load_dataset
from .runner import execute_experiment

router = APIRouter(prefix="/api/research", tags=["research"])


@router.get("/metrics")
def research_metrics() -> dict:
    return reporting.research_payload()


@router.get("/comparison")
def research_comparison() -> dict:
    return {"items": reporting.comparison_rows()}


@router.get("/experiments")
def list_experiments(limit: int = 50, offset: int = 0) -> dict:
    limit = max(1, min(limit, 200))
    offset = max(0, offset)
    items, total = db.list_experiments(limit=limit, offset=offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str) -> dict:
    experiment = db.get_experiment(experiment_id)
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    experiment["results"] = db.get_experiment_results(experiment_id)
    return experiment


@router.post("/experiments", status_code=202)
async def create_experiment(
    background: BackgroundTasks,
    dataset: UploadFile = File(...),
    name: str = Form(...),
    seed: int = Form(13),
    validation_ratio: float = Form(0.2),
    test_ratio: float = Form(0.2),
    run_ablation: bool = Form(True),
    sync: bool = Form(False),
) -> dict:
    settings = get_settings()
    if sync and not settings.allow_sync_experiments:
        raise HTTPException(
            status_code=403,
            detail=(
                "Synchronous experiments are disabled. Set IRIS_ALLOW_SYNC_EXPERIMENTS=true "
                "or use the asynchronous default."
            ),
        )
    if not dataset.filename:
        raise HTTPException(status_code=400, detail="A dataset file is required.")
    suffix = Path(dataset.filename).suffix.lower()
    if suffix not in {".jsonl", ".json"}:
        raise HTTPException(status_code=400, detail="Dataset must be a .jsonl or .json file.")
    if not 0.0 < validation_ratio < 0.5 or not 0.0 < test_ratio < 0.5:
        raise HTTPException(status_code=422, detail="Split ratios must be between 0 and 0.5.")
    if validation_ratio + test_ratio >= 0.8:
        raise HTTPException(status_code=422, detail="Validation and test ratios leave no training data.")

    payload = await dataset.read()
    if not payload:
        raise HTTPException(status_code=400, detail="The dataset file is empty.")
    if len(payload) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Dataset exceeds the upload limit.")

    settings.datasets_dir.mkdir(parents=True, exist_ok=True)
    stored = settings.datasets_dir / f"{db.new_id()}-{safe_filename(dataset.filename)}"
    stored.write_bytes(payload)

    try:
        parsed = load_dataset(stored)
    except DatasetError as exc:
        stored.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    experiment = db.create_experiment(
        name=name.strip() or parsed.name,
        dataset_name=parsed.name,
        dataset_path=str(stored),
        config={
            "seed": seed,
            "validation_ratio": validation_ratio,
            "test_ratio": test_ratio,
            "run_scenarios": True,
            "run_ablation": run_ablation,
            "dataset_meta": parsed.meta,
        },
    )

    if sync:
        execute_experiment(experiment["id"])
        refreshed = db.get_experiment(experiment["id"]) or experiment
        return {
            **refreshed,
            "dataset_meta": parsed.meta,
            "results": db.get_experiment_results(experiment["id"]),
        }

    background.add_task(execute_experiment, experiment["id"])
    return {
        "id": experiment["id"],
        "status": "pending",
        "name": experiment["name"],
        "dataset_meta": parsed.meta,
        "message": "Experiment queued. Poll /api/research/experiments/{id} for completion.",
    }
