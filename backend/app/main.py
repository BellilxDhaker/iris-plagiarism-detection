"""FastAPI application factory for the Iris analysis engine."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import database as db
from .api import health as health_handler
from .api import router as api_router
from .config import get_settings
from .research.routes import router as research_router

logger = logging.getLogger("iris")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    db.init_db()
    logger.info("Iris API ready (database=%s)", settings.database_path)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    db.init_db()

    app = FastAPI(
        title="Iris Multilingual Plagiarism API",
        version="0.2.0",
        description=(
            "Adaptive multilingual hybrid similarity fusion. Exposes document "
            "management, asynchronous analyses, passage-level evidence, and "
            "reproducible research evaluation endpoints. Similarity is evidence "
            "for human review, not proof of plagiarism."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router)
    app.include_router(research_router)

    @app.get("/health", include_in_schema=False)
    def health_alias():
        return health_handler()

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "service": "iris-analysis-engine",
            "docs": "/docs",
            "health": "/api/health",
        }

    return app


app = create_app()
