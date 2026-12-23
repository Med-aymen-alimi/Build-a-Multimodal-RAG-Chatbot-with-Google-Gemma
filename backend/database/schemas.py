"""Pydantic models shared by the storage layer, the services and the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DocumentKind = Literal["file", "context"]
IngestionStatus = Literal["pending", "indexed", "failed"]
Modality = Literal["text", "image"]
ChatMode = Literal["knowledge", "general"]

# How well an answer is supported:
#   grounded          sources were retrieved and the answer cites at least one
#   retrieved_uncited sources were retrieved but the answer cites none
#   insufficient      nothing relevant was found, or the model said so
#   direct_image      answered from an image the user attached
#   general           general chat mode, no retrieval
Grounding = Literal["grounded", "retrieved_uncited", "insufficient", "direct_image", "general"]


class DocumentRecord(BaseModel):
    id: str
    kind: DocumentKind
    title: str
    filename: str
    file_type: str
    file_path: str
    file_hash: str
    size_bytes: int
    page_count: int | None = None
    chunk_count: int = 0
    chunk_size: int
    chunk_overlap: int
    status: IngestionStatus
    error_message: str | None = None
    created_at: str
    indexed_at: str | None = None


class ChunkRecord(BaseModel):
    id: str
    document_id: str
    chunk_index: int
    page_number: int | None = None
    text: str
    created_at: str


class ImageRecord(BaseModel):
    id: str
    filename: str
    file_type: str
    file_path: str
    file_hash: str
    size_bytes: int
    width: int
    height: int
    status: IngestionStatus
    error_message: str | None = None
    created_at: str
    indexed_at: str | None = None


class ConversationRecord(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


class SourceReference(BaseModel):
    """One retrieved item, as shown to the user next to an answer."""

    label: int = Field(description="The [n] used for this source in the prompt")
    modality: Modality
    source_id: str = Field(description="Document ID or image ID")
    chunk_id: str | None = None
    filename: str
    title: str
    kind: Literal["file", "context", "image"]
    page_number: int | None = None
    chunk_index: int | None = None
    score: float
    excerpt: str | None = None
    cited: bool = False


class MessageRecord(BaseModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    mode: ChatMode
    grounding: Grounding | None = None
    sources: list[SourceReference] = Field(default_factory=list)
    attachment_name: str | None = None
    attachment_path: str | None = Field(default=None, exclude=True)
    latency_ms: int | None = None
    created_at: str


class ConversationDetail(ConversationRecord):
    messages: list[MessageRecord]


class ChatResponse(BaseModel):
    conversation_id: str
    user_message: MessageRecord
    assistant_message: MessageRecord
    used_model: bool = Field(
        description="False when the answer is a fixed system notice and Gemma was not called"
    )


class ContextCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)


class ContextEntry(DocumentRecord):
    text: str


class ReindexRequest(BaseModel):
    document_ids: list[str] | None = None
    image_ids: list[str] | None = None


class ReindexResult(BaseModel):
    documents_reindexed: int
    images_reindexed: int
    failures: dict[str, str] = Field(default_factory=dict)


class KnowledgeBaseStats(BaseModel):
    documents: int
    context_entries: int
    images: int
    chunks: int
    failed: int
    text_vectors: int
    image_vectors: int
