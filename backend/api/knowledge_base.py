"""Custom context, knowledge-base statistics, re-indexing and health."""

from __future__ import annotations

from fastapi import APIRouter, Response

from backend.api.deps import ContainerDep
from backend.database.schemas import (
    ContextCreate,
    ContextEntry,
    DocumentRecord,
    KnowledgeBaseStats,
    ReindexRequest,
    ReindexResult,
)

router = APIRouter(prefix="/api")


@router.post("/context", response_model=DocumentRecord, status_code=201, tags=["context"])
def add_context(body: ContextCreate, container: ContainerDep) -> DocumentRecord:
    return container.ingestion.ingest_context(body.title, body.text)


@router.get("/context", response_model=list[ContextEntry], tags=["context"])
def list_context(container: ContainerDep) -> list[ContextEntry]:
    return [
        container.ingestion.get_context(record.id)
        for record in container.metadata.list_documents(kind="context")
    ]


@router.delete("/context/{context_id}", status_code=204, tags=["context"])
def delete_context(context_id: str, container: ContainerDep) -> Response:
    container.ingestion.delete_document(context_id, kind="context")
    return Response(status_code=204)


@router.get("/knowledge-base/stats", response_model=KnowledgeBaseStats, tags=["knowledge base"])
def stats(container: ContainerDep) -> KnowledgeBaseStats:
    return container.ingestion.stats()


@router.post("/knowledge-base/reindex", response_model=ReindexResult, tags=["knowledge base"])
def reindex(container: ContainerDep, body: ReindexRequest | None = None) -> ReindexResult:
    body = body or ReindexRequest()
    return container.ingestion.reindex(body.document_ids, body.image_ids)


@router.get("/health", tags=["health"])
def health(container: ContainerDep) -> dict:
    """Liveness plus model status. It never triggers a model load."""
    container.metadata.ping()
    embedding = container.embedder.status()
    generation = container.generator.status()
    degraded = bool(embedding.get("error") or generation.get("error"))
    return {
        "status": "degraded" if degraded else "ok",
        "embedding": embedding,
        "generation": generation,
        "settings": {
            "top_k_text": container.settings.top_k_text,
            "top_k_images": container.settings.top_k_images,
            "text_score_threshold": container.settings.text_score_threshold,
            "image_score_threshold": container.settings.image_score_threshold,
            "chunk_size": container.settings.chunk_size,
            "chunk_overlap": container.settings.chunk_overlap,
            "history_limit": container.settings.history_limit,
            "max_upload_mb": container.settings.max_upload_mb,
        },
    }
