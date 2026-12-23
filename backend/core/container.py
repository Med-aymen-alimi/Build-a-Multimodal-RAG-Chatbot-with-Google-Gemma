"""Builds the object graph once per application instance."""

from __future__ import annotations

from dataclasses import dataclass

from backend.core.config import Settings
from backend.database.metadata_store import MetadataStore
from backend.database.vector_store import VectorStore
from backend.ingestion.ingestion_service import IngestionService
from backend.models.embedding_model import EmbeddingGemmaModel, EmbeddingModel
from backend.models.generation_model import GenerationModel, create_generation_model
from backend.rag.rag_service import RagService
from backend.rag.retriever import Retriever
from backend.services.conversation_service import ConversationService


@dataclass
class Container:
    settings: Settings
    metadata: MetadataStore
    vectors: VectorStore
    embedder: EmbeddingModel
    generator: GenerationModel
    ingestion: IngestionService
    conversations: ConversationService
    retriever: Retriever
    rag: RagService


def build_container(
    settings: Settings,
    embedder: EmbeddingModel | None = None,
    generator: GenerationModel | None = None,
) -> Container:
    """``embedder`` and ``generator`` can be injected; tests use test doubles.

    The real models load lazily, on first use.
    """
    settings.ensure_directories()
    metadata = MetadataStore(settings.sqlite_path)
    vectors = VectorStore(settings.chroma_dir, settings.embedding_dim)
    embedder = embedder or EmbeddingGemmaModel(settings)
    generator = generator or create_generation_model(settings)
    ingestion = IngestionService(settings, metadata, vectors, embedder)
    conversations = ConversationService(settings, metadata)
    retriever = Retriever(settings, metadata, vectors, embedder)
    rag = RagService(settings, retriever, generator, conversations, vectors)
    return Container(
        settings, metadata, vectors, embedder, generator, ingestion, conversations, retriever, rag
    )
