"""SQLite storage for structured metadata, chunk text and conversations.

SQLite is the source of truth. ChromaDB only holds vectors plus the IDs needed
to find the matching rows here.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.database.schemas import (
    ChunkRecord,
    ConversationRecord,
    DocumentKind,
    DocumentRecord,
    ImageRecord,
    MessageRecord,
    SourceReference,
)

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id            TEXT PRIMARY KEY,
    kind          TEXT NOT NULL CHECK (kind IN ('file', 'context')),
    title         TEXT NOT NULL,
    filename      TEXT NOT NULL,
    file_type     TEXT NOT NULL,
    file_path     TEXT NOT NULL,
    file_hash     TEXT NOT NULL UNIQUE,
    size_bytes    INTEGER NOT NULL,
    page_count    INTEGER,
    chunk_size    INTEGER NOT NULL,
    chunk_overlap INTEGER NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('pending', 'indexed', 'failed')),
    error_message TEXT,
    created_at    TEXT NOT NULL,
    indexed_at    TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    id          TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page_number INTEGER,
    text        TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    UNIQUE (document_id, chunk_index)
);

CREATE TABLE IF NOT EXISTS images (
    id            TEXT PRIMARY KEY,
    filename      TEXT NOT NULL,
    file_type     TEXT NOT NULL,
    file_path     TEXT NOT NULL,
    file_hash     TEXT NOT NULL UNIQUE,
    size_bytes    INTEGER NOT NULL,
    width         INTEGER NOT NULL,
    height        INTEGER NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('pending', 'indexed', 'failed')),
    error_message TEXT,
    created_at    TEXT NOT NULL,
    indexed_at    TEXT
);

CREATE TABLE IF NOT EXISTS conversations (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id              TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    mode            TEXT NOT NULL CHECK (mode IN ('knowledge', 'general')),
    grounding       TEXT,
    sources_json    TEXT NOT NULL DEFAULT '[]',
    attachment_name TEXT,
    attachment_path TEXT,
    latency_ms      INTEGER,
    created_at      TEXT NOT NULL,
    UNIQUE (conversation_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, seq);
"""


def new_id() -> str:
    return uuid.uuid4().hex


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MetadataStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """One short-lived connection per operation; commits or rolls back."""
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(SCHEMA)
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def ping(self) -> None:
        with self._connect() as db:
            db.execute("SELECT 1")

    # --- Documents ---------------------------------------------------------

    _DOCUMENT_SELECT = (
        "SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id) AS chunk_count "
        "FROM documents d "
    )

    def insert_document(self, record: DocumentRecord) -> None:
        self._insert("documents", record.model_dump(exclude={"chunk_count"}))

    def get_document(self, document_id: str) -> DocumentRecord | None:
        row = self._fetch_one(self._DOCUMENT_SELECT + "WHERE d.id = ?", (document_id,))
        return DocumentRecord(**row) if row else None

    def find_document_by_hash(self, file_hash: str) -> DocumentRecord | None:
        row = self._fetch_one(self._DOCUMENT_SELECT + "WHERE d.file_hash = ?", (file_hash,))
        return DocumentRecord(**row) if row else None

    def list_documents(self, kind: DocumentKind | None = None) -> list[DocumentRecord]:
        sql, params = self._DOCUMENT_SELECT, ()
        if kind:
            sql, params = sql + "WHERE d.kind = ? ", (kind,)
        rows = self._fetch_all(sql + "ORDER BY d.created_at DESC, d.rowid DESC", params)
        return [DocumentRecord(**row) for row in rows]

    def rename_document(self, document_id: str, title: str, filename: str) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE documents SET title = ?, filename = ? WHERE id = ?",
                (title, filename, document_id),
            )

    def set_document_status(
        self, document_id: str, status: str, error: str | None = None
    ) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE documents SET status = ?, error_message = ?, "
                "indexed_at = CASE WHEN ? = 'indexed' THEN ? ELSE indexed_at END WHERE id = ?",
                (status, error, status, utc_now(), document_id),
            )

    def replace_chunks(
        self,
        document_id: str,
        chunks: list[ChunkRecord],
        *,
        page_count: int | None,
        chunk_size: int,
        chunk_overlap: int,
    ) -> None:
        """Swap a document's chunks and mark it indexed, in one transaction."""
        with self._connect() as db:
            db.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            db.executemany(
                "INSERT INTO chunks (id, document_id, chunk_index, page_number, text, created_at) "
                "VALUES (:id, :document_id, :chunk_index, :page_number, :text, :created_at)",
                [chunk.model_dump() for chunk in chunks],
            )
            db.execute(
                "UPDATE documents SET status = 'indexed', error_message = NULL, indexed_at = ?, "
                "page_count = ?, chunk_size = ?, chunk_overlap = ? WHERE id = ?",
                (utc_now(), page_count, chunk_size, chunk_overlap, document_id),
            )

    def list_chunks(self, document_id: str) -> list[ChunkRecord]:
        rows = self._fetch_all(
            "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index", (document_id,)
        )
        return [ChunkRecord(**row) for row in rows]

    def get_chunk(self, chunk_id: str) -> ChunkRecord | None:
        row = self._fetch_one("SELECT * FROM chunks WHERE id = ?", (chunk_id,))
        return ChunkRecord(**row) if row else None

    def delete_document(self, document_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM documents WHERE id = ?", (document_id,))

    # --- Images ------------------------------------------------------------

    def insert_image(self, record: ImageRecord) -> None:
        self._insert("images", record.model_dump())

    def get_image(self, image_id: str) -> ImageRecord | None:
        row = self._fetch_one("SELECT * FROM images WHERE id = ?", (image_id,))
        return ImageRecord(**row) if row else None

    def find_image_by_hash(self, file_hash: str) -> ImageRecord | None:
        row = self._fetch_one("SELECT * FROM images WHERE file_hash = ?", (file_hash,))
        return ImageRecord(**row) if row else None

    def list_images(self) -> list[ImageRecord]:
        rows = self._fetch_all("SELECT * FROM images ORDER BY created_at DESC, rowid DESC")
        return [ImageRecord(**row) for row in rows]

    def rename_image(self, image_id: str, filename: str) -> None:
        with self._connect() as db:
            db.execute("UPDATE images SET filename = ? WHERE id = ?", (filename, image_id))

    def set_image_status(self, image_id: str, status: str, error: str | None = None) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE images SET status = ?, error_message = ?, "
                "indexed_at = CASE WHEN ? = 'indexed' THEN ? ELSE indexed_at END WHERE id = ?",
                (status, error, status, utc_now(), image_id),
            )

    def delete_image(self, image_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM images WHERE id = ?", (image_id,))

    # --- Conversations -----------------------------------------------------

    _CONVERSATION_SELECT = (
        "SELECT v.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = v.id) "
        "AS message_count FROM conversations v "
    )

    def create_conversation(self, title: str) -> ConversationRecord:
        now = utc_now()
        record = ConversationRecord(id=new_id(), title=title, created_at=now, updated_at=now)
        self._insert("conversations", record.model_dump(exclude={"message_count"}))
        return record

    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        row = self._fetch_one(self._CONVERSATION_SELECT + "WHERE v.id = ?", (conversation_id,))
        return ConversationRecord(**row) if row else None

    def list_conversations(self) -> list[ConversationRecord]:
        rows = self._fetch_all(
            self._CONVERSATION_SELECT + "ORDER BY v.updated_at DESC, v.rowid DESC"
        )
        return [ConversationRecord(**row) for row in rows]

    def delete_conversation(self, conversation_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    def add_messages(self, messages: list[MessageRecord]) -> None:
        """Append messages atomically, so a turn is never stored half-finished."""
        with self._connect() as db:
            for message in messages:
                values: dict[str, Any] = message.model_dump(exclude={"sources"})
                values["attachment_path"] = message.attachment_path
                values["sources_json"] = json.dumps([s.model_dump() for s in message.sources])
                db.execute(
                    "INSERT INTO messages (id, conversation_id, seq, role, content, mode, "
                    "grounding, sources_json, attachment_name, attachment_path, latency_ms, "
                    "created_at) VALUES (:id, :conversation_id, "
                    "(SELECT COALESCE(MAX(seq), 0) + 1 FROM messages "
                    " WHERE conversation_id = :conversation_id), "
                    ":role, :content, :mode, :grounding, :sources_json, :attachment_name, "
                    ":attachment_path, :latency_ms, :created_at)",
                    values,
                )
                db.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (message.created_at, message.conversation_id),
                )

    def list_messages(self, conversation_id: str) -> list[MessageRecord]:
        rows = self._fetch_all(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY seq", (conversation_id,)
        )
        return [self._to_message(row) for row in rows]

    def get_message(self, message_id: str) -> MessageRecord | None:
        row = self._fetch_one("SELECT * FROM messages WHERE id = ?", (message_id,))
        return self._to_message(row) if row else None

    # --- Helpers -----------------------------------------------------------

    def count(self, sql_table_filter: str) -> int:
        row = self._fetch_one(f"SELECT COUNT(*) AS n FROM {sql_table_filter}")
        return int(row["n"]) if row else 0

    @staticmethod
    def _to_message(row: dict[str, Any]) -> MessageRecord:
        sources = [SourceReference(**item) for item in json.loads(row.pop("sources_json"))]
        row.pop("seq", None)
        return MessageRecord(sources=sources, **row)

    def _insert(self, table: str, values: dict[str, Any]) -> None:
        # Table and column names come from this module and Pydantic models,
        # never from user input; values are always bound parameters.
        columns = ", ".join(values)
        placeholders = ", ".join(f":{column}" for column in values)
        with self._connect() as db:
            db.execute(f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", values)

    def _fetch_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute(sql, params).fetchone()
        return dict(row) if row else None

    def _fetch_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(sql, params).fetchall()
        return [dict(row) for row in rows]
