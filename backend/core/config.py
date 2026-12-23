"""Application configuration, read from environment variables and ``.env``.

Every setting is prefixed with ``KA_`` (for "knowledge assistant"), except
``HF_HOME``, which keeps the name the Hugging Face libraries expect.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The two models this project is built on. They are configurable so that a
# local directory or a mirror can be used, but there is no fallback model:
# if loading fails, the request fails.
DEFAULT_GENERATION_MODEL = "google/gemma-4-E2B-it"
DEFAULT_EMBEDDING_MODEL = "google/embeddinggemma-2"


class Settings(BaseSettings):
    """Typed view of the application configuration."""

    model_config = SettingsConfigDict(
        env_prefix="KA_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Storage ---------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    hf_home: str | None = Field(default=None, validation_alias="HF_HOME")

    # --- Embedding model ---------------------------------------------------
    embedding_model_id: str = DEFAULT_EMBEDDING_MODEL
    embedding_device: str = "cpu"
    # float16 is deliberately not an option: the model card states it yields
    # NaN or silently degraded embeddings.
    embedding_dtype: Literal["float32", "bfloat16"] = "float32"
    embedding_dim: Literal[128, 256, 512, 768] = 768
    embedding_batch_size: int = Field(default=8, ge=1, le=64)

    # --- Generation model --------------------------------------------------
    generation_backend: Literal["transformers", "llama_cpp"] = "transformers"
    generation_model_id: str = DEFAULT_GENERATION_MODEL
    generation_dtype: Literal["auto", "bfloat16", "float32"] = "auto"
    generation_device: str = "auto"
    llama_server_url: str = "http://127.0.0.1:8080"
    gguf_repo_id: str = "google/gemma-4-E2B-it-qat-q4_0-gguf"
    gguf_model_file: str = "gemma-4-E2B_q4_0-it.gguf"
    gguf_mmproj_file: str = "gemma-4-E2B-it-mmproj.gguf"
    generation_timeout_s: float = Field(default=900, gt=0)

    # Sampling values recommended on the Gemma 4 model card.
    max_new_tokens: int = Field(default=512, ge=16, le=4096)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k_sampling: int = Field(default=64, ge=1)

    # --- Chunking ----------------------------------------------------------
    chunk_size: int = Field(default=1000, ge=100, le=6000, description="characters")
    chunk_overlap: int = Field(default=150, ge=0, description="characters")

    # --- Retrieval ---------------------------------------------------------
    top_k_text: int = Field(default=4, ge=0, le=20)
    top_k_images: int = Field(default=2, ge=0, le=10)
    # Cosine similarity. Text-to-text and text-to-image scores live on
    # different scales, so each modality has its own threshold.
    text_score_threshold: float = Field(default=0.60, ge=-1.0, le=1.0)
    image_score_threshold: float = Field(default=0.65, ge=-1.0, le=1.0)
    max_context_chars: int = Field(default=8000, ge=500)

    # --- Conversation ------------------------------------------------------
    history_limit: int = Field(default=6, ge=0, le=50, description="messages")

    # --- Upload limits -----------------------------------------------------
    max_upload_mb: int = Field(default=25, ge=1, le=500)
    max_image_pixels: int = Field(default=40_000_000, ge=10_000)
    max_context_text_chars: int = Field(default=100_000, ge=100)

    log_level: str = "INFO"

    @field_validator("data_dir")
    @classmethod
    def _resolve_data_dir(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @model_validator(mode="after")
    def _check_overlap(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("KA_CHUNK_OVERLAP must be smaller than KA_CHUNK_SIZE")
        return self

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def attachments_dir(self) -> Path:
        return self.data_dir / "attachments"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "metadata.sqlite3"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        for directory in (
            self.data_dir,
            self.documents_dir,
            self.images_dir,
            self.attachments_dir,
            self.chroma_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def export_hf_home(self) -> None:
        """Point the Hugging Face cache at ``HF_HOME``.

        Must run before ``transformers`` or ``huggingface_hub`` is imported,
        because both read the variable at import time.
        """
        if not self.hf_home:
            return
        path = Path(self.hf_home)
        if not path.is_absolute():
            path = (PROJECT_ROOT / path).resolve()
        os.environ["HF_HOME"] = str(path)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.export_hf_home()
    return settings
