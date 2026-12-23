"""EmbeddingGemma 2 (text and vision) through Sentence Transformers.

Input formats follow the model card:

* queries use the ``SearchQuery`` prompt;
* documents use ``title: {title} | text: {text}`` (the ``Document`` prompt with
  a real title filled in);
* images are passed as ``{"image": ...}`` with no prompt.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Protocol

from PIL import Image

from backend.core.config import Settings
from backend.core.exceptions import ModelUnavailableError

logger = logging.getLogger(__name__)

QUERY_PROMPT_NAME = "SearchQuery"
NATIVE_DIMENSION = 768


class EmbeddingModel(Protocol):
    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, documents: list[tuple[str, str]]) -> list[list[float]]:
        """Embed ``(title, text)`` pairs."""
        ...

    def embed_images(self, images: list[Image.Image]) -> list[list[float]]: ...

    def status(self) -> dict[str, Any]: ...


def format_document(title: str, text: str) -> str:
    return f"title: {title.strip() or 'none'} | text: {text}"


class EmbeddingGemmaModel:
    """Loads the model on first use and keeps it in memory."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: Any = None
        self._error: str | None = None
        self._lock = threading.Lock()

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], prompt_name=QUERY_PROMPT_NAME)[0]

    def embed_documents(self, documents: list[tuple[str, str]]) -> list[list[float]]:
        if not documents:
            return []
        return self._encode([format_document(title, text) for title, text in documents])

    def embed_images(self, images: list[Image.Image]) -> list[list[float]]:
        if not images:
            return []
        return self._encode([{"image": image} for image in images])

    def status(self) -> dict[str, Any]:
        return {
            "model_id": self.settings.embedding_model_id,
            "device": self.settings.embedding_device,
            "dtype": self.settings.embedding_dtype,
            "dimension": self.settings.embedding_dim,
            "loaded": self._model is not None,
            "error": self._error,
        }

    def _encode(self, inputs: list[Any], prompt_name: str | None = None) -> list[list[float]]:
        with self._lock:
            model = self._load()
            truncate = (
                self.settings.embedding_dim
                if self.settings.embedding_dim < NATIVE_DIMENSION
                else None
            )
            try:
                vectors = model.encode(
                    inputs,
                    prompt_name=prompt_name,
                    batch_size=self.settings.embedding_batch_size,
                    normalize_embeddings=True,  # renormalizes after truncation
                    truncate_dim=truncate,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            except Exception as error:
                logger.exception("Embedding failed")
                raise ModelUnavailableError(f"Embedding failed: {error}") from error
        return vectors.tolist()

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        model_id = self.settings.embedding_model_id
        logger.info("Loading embedding model %s …", model_id)
        started = time.perf_counter()
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                model_id,
                device=self.settings.embedding_device,
                # Audio is not used, so its encoder is not loaded.
                config_kwargs={"audio_config": None},
                model_kwargs={"dtype": getattr(torch, self.settings.embedding_dtype)},
            )
        except Exception as error:
            self._error = f"Could not load {model_id}: {error}"
            logger.exception("Could not load the embedding model")
            raise ModelUnavailableError(self._error) from error
        self._error = None
        logger.info("Embedding model loaded in %.1f s", time.perf_counter() - started)
        return self._model
