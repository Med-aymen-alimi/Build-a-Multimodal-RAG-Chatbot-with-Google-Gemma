"""Unified text and image retrieval from a single text query."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from backend.core.config import Settings
from backend.database.metadata_store import MetadataStore
from backend.database.schemas import Modality
from backend.database.vector_store import VectorStore
from backend.models.embedding_model import EmbeddingModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedItem:
    """A search hit with its actual content, ready for the generation model."""

    modality: Modality
    score: float
    source_id: str
    filename: str
    title: str
    kind: str  # 'file', 'context' or 'image'
    chunk_id: str | None = None
    chunk_index: int | None = None
    page_number: int | None = None
    text: str | None = None
    image_path: Path | None = None


class Retriever:
    def __init__(
        self,
        settings: Settings,
        metadata: MetadataStore,
        vectors: VectorStore,
        embedder: EmbeddingModel,
    ) -> None:
        self.settings = settings
        self.metadata = metadata
        self.vectors = vectors
        self.embedder = embedder

    def retrieve(
        self,
        query: str,
        top_k_text: int | None = None,
        top_k_images: int | None = None,
        apply_thresholds: bool = True,
    ) -> list[RetrievedItem]:
        """Return up to ``top_k_text`` passages followed by ``top_k_images`` images.

        Each modality is ranked and thresholded on its own scale.
        """
        top_k_text = self.settings.top_k_text if top_k_text is None else top_k_text
        top_k_images = self.settings.top_k_images if top_k_images is None else top_k_images
        if not query.strip() or (top_k_text <= 0 and top_k_images <= 0):
            return []
        if self.vectors.count("text") == 0 and self.vectors.count("image") == 0:
            return []  # nothing indexed: do not load the model for nothing

        embedding = self.embedder.embed_query(query)
        text_floor = self.settings.text_score_threshold if apply_thresholds else -1.0
        image_floor = self.settings.image_score_threshold if apply_thresholds else -1.0
        items = self._text_items(embedding, top_k_text, text_floor)
        items += self._image_items(embedding, top_k_images, image_floor)
        logger.info(
            "Retrieved %d items: %s",
            len(items),
            ", ".join(f"{i.modality}:{i.filename}={i.score:.3f}" for i in items) or "none",
        )
        return items

    def _text_items(self, embedding: list[float], limit: int, floor: float) -> list[RetrievedItem]:
        items: list[RetrievedItem] = []
        for hit in self.vectors.query("text", embedding, limit):
            if hit.score < floor:
                continue
            chunk = self.metadata.get_chunk(hit.id)
            document = self.metadata.get_document(chunk.document_id) if chunk else None
            if chunk is None or document is None:
                logger.warning("Skipping vector %s: it has no metadata row", hit.id)
                continue
            items.append(
                RetrievedItem(
                    modality="text",
                    score=hit.score,
                    source_id=document.id,
                    filename=document.filename,
                    title=document.title,
                    kind=document.kind,
                    chunk_id=chunk.id,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    text=chunk.text,
                )
            )
        return items

    def _image_items(self, embedding: list[float], limit: int, floor: float) -> list[RetrievedItem]:
        items: list[RetrievedItem] = []
        for hit in self.vectors.query("image", embedding, limit):
            if hit.score < floor:
                continue
            image = self.metadata.get_image(hit.id)
            if image is None or not Path(image.file_path).is_file():
                logger.warning("Skipping image vector %s: metadata or file is missing", hit.id)
                continue
            items.append(
                RetrievedItem(
                    modality="image",
                    score=hit.score,
                    source_id=image.id,
                    filename=image.filename,
                    title=Path(image.filename).stem,
                    kind="image",
                    image_path=Path(image.file_path),
                )
            )
        return items
