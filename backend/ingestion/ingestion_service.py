"""Ingestion, deletion and re-indexing of knowledge-base content.

This is the only module that writes to all three stores (files, SQLite,
ChromaDB), so the consistency rules live in one place:

* a record is ``indexed`` only after its vectors are stored;
* a failure leaves the record as ``failed`` with the reason, and no vectors;
* deleting removes vectors, rows and the original file.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from pathlib import Path, PurePosixPath

from backend.core.config import Settings
from backend.core.exceptions import (
    AppError,
    DuplicateContentError,
    FileTooLargeError,
    IngestionError,
    InvalidInputError,
    NotFoundError,
    UnsupportedFileTypeError,
)
from backend.database.metadata_store import MetadataStore, new_id, utc_now
from backend.database.schemas import (
    ChunkRecord,
    ContextEntry,
    DocumentKind,
    DocumentRecord,
    ImageRecord,
    KnowledgeBaseStats,
    ReindexResult,
)
from backend.database.vector_store import VectorStore
from backend.ingestion.document_loader import DOCUMENT_TYPES, check_signature, load_document
from backend.ingestion.image_loader import IMAGE_TYPES, load_image_bytes, open_rgb
from backend.ingestion.text_chunker import chunk_pages
from backend.models.embedding_model import EmbeddingModel

logger = logging.getLogger(__name__)


def safe_filename(filename: str) -> str:
    """A display name with no directory parts or control characters.

    Files are stored under generated IDs, so this name is never used as a path.
    """
    name = PurePosixPath(filename.replace("\\", "/")).name
    name = re.sub(r"[\x00-\x1f<>:\"|?*]", "_", name).strip(" .")
    if not name:
        raise InvalidInputError("The file has no usable name.")
    return name[-180:]


def file_extension(filename: str) -> str:
    return Path(filename).suffix.lower().lstrip(".")


class IngestionService:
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
        # Writes are serialized: duplicate detection and replace must not race.
        self._lock = threading.RLock()

    # --- Documents and custom context --------------------------------------

    def ingest_document(self, filename: str, data: bytes, replace: bool = False) -> DocumentRecord:
        name = safe_filename(filename)
        file_type = file_extension(name)
        if file_type not in DOCUMENT_TYPES:
            raise UnsupportedFileTypeError(
                f"Unsupported document type '.{file_type}'. Allowed: {', '.join(DOCUMENT_TYPES)}."
            )
        self._check_size(data)
        check_signature(data, file_type)
        return self._add_document("file", Path(name).stem, name, file_type, data, replace)

    def ingest_context(self, title: str, text: str) -> DocumentRecord:
        title, text = title.strip(), text.strip()
        if not title or not text:
            raise InvalidInputError("Both a title and some text are required.")
        if len(text) > self.settings.max_context_text_chars:
            raise FileTooLargeError(
                f"Text is longer than {self.settings.max_context_text_chars:,} characters."
            )
        return self._add_document(
            "context", title[:200], title[:200], "txt", text.encode("utf-8"), replace=False
        )

    def get_context(self, document_id: str) -> ContextEntry:
        record = self._require_document(document_id, kind="context")
        text = Path(record.file_path).read_text(encoding="utf-8")
        return ContextEntry(**record.model_dump(), text=text)

    def delete_document(self, document_id: str, kind: DocumentKind | None = None) -> None:
        with self._lock:
            record = self._require_document(document_id, kind)
            self.vectors.delete_source("text", document_id)
            self.metadata.delete_document(document_id)  # chunks cascade
            Path(record.file_path).unlink(missing_ok=True)
        logger.info("Deleted document %s (%s)", document_id, record.filename)

    def _add_document(
        self,
        kind: DocumentKind,
        title: str,
        filename: str,
        file_type: str,
        data: bytes,
        replace: bool,
    ) -> DocumentRecord:
        file_hash = hashlib.sha256(data).hexdigest()
        with self._lock:
            existing = self.metadata.find_document_by_hash(file_hash)
            if existing:
                # A failed attempt is retried without asking.
                if not replace and existing.status != "failed":
                    raise DuplicateContentError(
                        f"This content is already indexed as '{existing.filename}'.",
                        {"existing_id": existing.id, "existing_name": existing.filename},
                    )
                if existing.status == "indexed" and existing.kind == kind:
                    # Same bytes: re-index in place, so a failure keeps the old index.
                    self.metadata.rename_document(existing.id, title, filename)
                    self._index_document(existing.id)
                    return self._require_document(existing.id)
                self.delete_document(existing.id)

            document_id = new_id()
            path = self.settings.documents_dir / f"{document_id}.{file_type}"
            path.write_bytes(data)
            self.metadata.insert_document(
                DocumentRecord(
                    id=document_id,
                    kind=kind,
                    title=title,
                    filename=filename,
                    file_type=file_type,
                    file_path=str(path),
                    file_hash=file_hash,
                    size_bytes=len(data),
                    chunk_size=self.settings.chunk_size,
                    chunk_overlap=self.settings.chunk_overlap,
                    status="pending",
                    created_at=utc_now(),
                )
            )
            self._index_document(document_id)
        return self._require_document(document_id)

    def _index_document(self, document_id: str) -> None:
        """Extract, chunk, embed and store one document.

        Vectors are computed before anything is replaced, so a failed re-index
        keeps the previous chunks searchable.
        """
        record = self._require_document(document_id)
        try:
            pages = load_document(Path(record.file_path).read_bytes(), record.file_type)
            pieces = chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
            embeddings = self.embedder.embed_documents(
                [(record.title, piece.text) for piece in pieces]
            )
            if len(embeddings) != len(pieces):
                raise IngestionError("The embedding model returned the wrong number of vectors.")

            now = utc_now()
            chunks = [
                ChunkRecord(
                    id=new_id(),
                    document_id=document_id,
                    chunk_index=piece.index,
                    page_number=piece.page_number,
                    text=piece.text,
                    created_at=now,
                )
                for piece in pieces
            ]
            old_ids = self.vectors.ids_for_source("text", document_id)
            self.vectors.upsert(
                "text",
                [c.id for c in chunks],
                embeddings,
                [{"source_id": document_id, "chunk_index": c.chunk_index} for c in chunks],
            )
            self.metadata.replace_chunks(
                document_id,
                chunks,
                page_count=max((p.number for p in pages if p.number), default=None),
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            self.vectors.delete_ids("text", old_ids)
        except Exception as error:
            self._record_failure(document_id, record.filename, error, is_image=False)
            raise self._as_app_error(error) from error
        logger.info("Indexed '%s': %d chunks", record.filename, len(pieces))

    # --- Images --------------------------------------------------------------

    def ingest_image(self, filename: str, data: bytes, replace: bool = False) -> ImageRecord:
        name = safe_filename(filename)
        if file_extension(name) not in IMAGE_TYPES:
            raise UnsupportedFileTypeError(
                f"Unsupported image type. Allowed: {', '.join(IMAGE_TYPES)}."
            )
        self._check_size(data)
        loaded = load_image_bytes(data, self.settings.max_image_pixels)
        file_hash = hashlib.sha256(data).hexdigest()

        with self._lock:
            existing = self.metadata.find_image_by_hash(file_hash)
            if existing:
                if not replace and existing.status != "failed":
                    raise DuplicateContentError(
                        f"This image is already indexed as '{existing.filename}'.",
                        {"existing_id": existing.id, "existing_name": existing.filename},
                    )
                if existing.status == "indexed":
                    self.metadata.rename_image(existing.id, name)
                    self._index_image(existing.id)
                    return self._require_image(existing.id)
                self.delete_image(existing.id)

            image_id = new_id()
            path = self.settings.images_dir / f"{image_id}.{loaded.file_type}"
            path.write_bytes(data)  # the original, untouched
            self.metadata.insert_image(
                ImageRecord(
                    id=image_id,
                    filename=name,
                    file_type=loaded.file_type,
                    file_path=str(path),
                    file_hash=file_hash,
                    size_bytes=len(data),
                    width=loaded.width,
                    height=loaded.height,
                    status="pending",
                    created_at=utc_now(),
                )
            )
            self._index_image(image_id)
        return self._require_image(image_id)

    def delete_image(self, image_id: str) -> None:
        with self._lock:
            record = self._require_image(image_id)
            self.vectors.delete_source("image", image_id)
            self.metadata.delete_image(image_id)
            Path(record.file_path).unlink(missing_ok=True)
        logger.info("Deleted image %s (%s)", image_id, record.filename)

    def _index_image(self, image_id: str) -> None:
        record = self._require_image(image_id)
        try:
            embeddings = self.embedder.embed_images([open_rgb(Path(record.file_path))])
            self.vectors.upsert("image", [image_id], embeddings, [{"source_id": image_id}])
            self.metadata.set_image_status(image_id, "indexed")
        except Exception as error:
            self._record_failure(image_id, record.filename, error, is_image=True)
            raise self._as_app_error(error) from error
        logger.info("Indexed image '%s'", record.filename)

    # --- Knowledge base --------------------------------------------------------

    def reindex(
        self, document_ids: list[str] | None = None, image_ids: list[str] | None = None
    ) -> ReindexResult:
        """Re-process stored originals. With no IDs at all, re-index everything."""
        everything = document_ids is None and image_ids is None
        with self._lock:
            if everything:
                document_ids = [d.id for d in self.metadata.list_documents()]
                image_ids = [i.id for i in self.metadata.list_images()]
            result = ReindexResult(documents_reindexed=0, images_reindexed=0)
            for document_id in document_ids or []:
                try:
                    self._index_document(document_id)
                    result.documents_reindexed += 1
                except AppError as error:
                    result.failures[document_id] = error.message
            for image_id in image_ids or []:
                try:
                    self._index_image(image_id)
                    result.images_reindexed += 1
                except AppError as error:
                    result.failures[image_id] = error.message
        return result

    def stats(self) -> KnowledgeBaseStats:
        return KnowledgeBaseStats(
            documents=self.metadata.count("documents WHERE kind = 'file' AND status = 'indexed'"),
            context_entries=self.metadata.count(
                "documents WHERE kind = 'context' AND status = 'indexed'"
            ),
            images=self.metadata.count("images WHERE status = 'indexed'"),
            chunks=self.metadata.count("chunks"),
            failed=self.metadata.count("documents WHERE status = 'failed'")
            + self.metadata.count("images WHERE status = 'failed'"),
            text_vectors=self.vectors.count("text"),
            image_vectors=self.vectors.count("image"),
        )

    # --- Helpers -------------------------------------------------------------

    def _check_size(self, data: bytes) -> None:
        if not data:
            raise InvalidInputError("The file is empty.")
        if len(data) > self.settings.max_upload_bytes:
            raise FileTooLargeError(f"Files are limited to {self.settings.max_upload_mb} MB.")

    def _require_document(
        self, document_id: str, kind: DocumentKind | None = None
    ) -> DocumentRecord:
        record = self.metadata.get_document(document_id)
        if record is None or (kind and record.kind != kind):
            label = "Context entry" if kind == "context" else "Document"
            raise NotFoundError(f"{label} '{document_id}' does not exist.")
        return record

    def _require_image(self, image_id: str) -> ImageRecord:
        record = self.metadata.get_image(image_id)
        if record is None:
            raise NotFoundError(f"Image '{image_id}' does not exist.")
        return record

    def _record_failure(
        self, source_id: str, name: str, error: Exception, *, is_image: bool
    ) -> None:
        logger.error("Indexing '%s' failed: %s", name, error, exc_info=error)
        reason = str(error)[:500]
        if is_image:
            record = self._require_image(source_id)
            if record.status != "indexed":
                self.metadata.set_image_status(source_id, "failed", reason)
        else:
            document = self._require_document(source_id)
            if document.status != "indexed":
                self.vectors.delete_source("text", source_id)
                self.metadata.set_document_status(source_id, "failed", reason)

    @staticmethod
    def _as_app_error(error: Exception) -> AppError:
        if isinstance(error, AppError):
            return error
        return IngestionError(f"Indexing failed: {error}")
