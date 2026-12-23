"""ChromaDB wrapper with one cosine collection per modality.

Both collections hold EmbeddingGemma 2 vectors from the same embedding space.
They are kept apart because a text query scores text passages much higher than
images; in a single ranked list, text would push images out of the top K.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.database.schemas import Modality


@dataclass(frozen=True)
class VectorHit:
    id: str
    score: float  # cosine similarity, higher is closer
    metadata: dict[str, Any]


class VectorStore:
    def __init__(self, path: Path, dimension: int) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        # The dimension is part of the name so that vectors of different sizes
        # are never mixed. After changing it, run a re-index.
        self._collections = {
            modality: self._client.get_or_create_collection(
                name=f"{modality}_{dimension}d",
                configuration={"hnsw": {"space": "cosine"}},
                embedding_function=None,
            )
            for modality in ("text", "image")
        }

    def upsert(
        self,
        modality: Modality,
        ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if ids:
            self._collections[modality].upsert(ids=ids, embeddings=embeddings, metadatas=metadatas)

    def delete_source(self, modality: Modality, source_id: str) -> None:
        """Remove every vector belonging to one document or image."""
        self._collections[modality].delete(where={"source_id": source_id})

    def delete_ids(self, modality: Modality, ids: list[str]) -> None:
        if ids:
            self._collections[modality].delete(ids=ids)

    def ids_for_source(self, modality: Modality, source_id: str) -> list[str]:
        return self._collections[modality].get(where={"source_id": source_id}, include=[])["ids"]

    def query(self, modality: Modality, embedding: list[float], limit: int) -> list[VectorHit]:
        collection = self._collections[modality]
        limit = min(limit, collection.count())
        if limit <= 0:
            return []
        result = collection.query(
            query_embeddings=[embedding], n_results=limit, include=["metadatas", "distances"]
        )
        return [
            VectorHit(id=hit_id, score=1.0 - float(distance), metadata=dict(metadata or {}))
            for hit_id, distance, metadata in zip(
                result["ids"][0], result["distances"][0], result["metadatas"][0]
            )
        ]

    def count(self, modality: Modality) -> int:
        return self._collections[modality].count()
