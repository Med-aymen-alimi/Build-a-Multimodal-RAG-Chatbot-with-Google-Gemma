"""FastAPI application factory.

Run with:  uvicorn backend.main:create_app --factory --port 8000
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.api import chat, documents, images, knowledge_base
from backend.core.config import Settings, get_settings
from backend.core.container import build_container
from backend.core.exceptions import AppError
from backend.core.logging import configure_logging
from backend.models.embedding_model import EmbeddingModel
from backend.models.generation_model import GenerationModel

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    embedder: EmbeddingModel | None = None,
    generator: GenerationModel | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.logs_dir)

    app = FastAPI(
        title="Multimodal Knowledge Assistant API",
        description="Multimodal RAG with Gemma 4 and EmbeddingGemma 2.",
        version="1.0.0",
    )
    app.state.container = build_container(settings, embedder, generator)

    @app.exception_handler(AppError)
    def handle_app_error(_: Request, error: AppError) -> JSONResponse:
        if error.status_code >= 500:
            logger.error("%s: %s", error.code, error.message)
        return _error(error.status_code, error.code, error.message, error.details)

    @app.exception_handler(RequestValidationError)
    def handle_validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in item['loc'][1:]) or item['loc'][0]}: {item['msg']}"
            for item in error.errors()
        )
        return _error(422, "invalid_request", problems, {})

    @app.exception_handler(Exception)
    def handle_unexpected_error(request: Request, error: Exception) -> JSONResponse:
        # The details go to the log, not to the client.
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return _error(500, "internal_error", "Unexpected server error. See the backend log.", {})

    app.include_router(chat.router)
    app.include_router(documents.router)
    app.include_router(images.router)
    app.include_router(knowledge_base.router)
    return app


def _error(status: int, code: str, message: str, details: dict) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "details": details}},
    )
