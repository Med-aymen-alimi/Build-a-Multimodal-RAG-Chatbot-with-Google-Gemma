"""Conversation history and chat attachments."""

from __future__ import annotations

from pathlib import Path

from backend.core.config import Settings
from backend.core.exceptions import FileTooLargeError, NotFoundError, UnsupportedFileTypeError
from backend.database.metadata_store import MetadataStore
from backend.database.schemas import ConversationDetail, ConversationRecord, MessageRecord
from backend.ingestion.image_loader import IMAGE_TYPES, load_image_bytes
from backend.ingestion.ingestion_service import file_extension, safe_filename


class ConversationService:
    def __init__(self, settings: Settings, metadata: MetadataStore) -> None:
        self.settings = settings
        self.metadata = metadata

    def create(self, first_message: str) -> ConversationRecord:
        title = " ".join(first_message.split())
        if len(title) > 60:
            title = title[:60].rsplit(" ", 1)[0] + "…"
        return self.metadata.create_conversation(title)

    def list(self) -> list[ConversationRecord]:
        return self.metadata.list_conversations()

    def get(self, conversation_id: str) -> ConversationDetail:
        record = self._require(conversation_id)
        return ConversationDetail(
            **record.model_dump(), messages=self.metadata.list_messages(conversation_id)
        )

    def messages(self, conversation_id: str) -> list[MessageRecord]:
        self._require(conversation_id)
        return self.metadata.list_messages(conversation_id)

    def add_turn(self, user: MessageRecord, assistant: MessageRecord) -> None:
        self.metadata.add_messages([user, assistant])

    def delete(self, conversation_id: str) -> None:
        messages = self.messages(conversation_id)
        self.metadata.delete_conversation(conversation_id)
        for message in messages:
            if message.attachment_path:
                Path(message.attachment_path).unlink(missing_ok=True)

    def save_attachment(self, message_id: str, filename: str, data: bytes) -> tuple[str, Path]:
        """Store an image attached in the chat. It is not added to the knowledge base."""
        name = safe_filename(filename)
        if file_extension(name) not in IMAGE_TYPES:
            raise UnsupportedFileTypeError("Only PNG, JPEG and WEBP images can be attached.")
        if len(data) > self.settings.max_upload_bytes:
            raise FileTooLargeError(f"Files are limited to {self.settings.max_upload_mb} MB.")
        loaded = load_image_bytes(data, self.settings.max_image_pixels)
        path = self.settings.attachments_dir / f"{message_id}.{loaded.file_type}"
        path.write_bytes(data)
        return name, path

    def attachment(self, message_id: str) -> tuple[str, Path]:
        message = self.metadata.get_message(message_id)
        if not message or not message.attachment_path:
            raise NotFoundError("This message has no attachment.")
        path = Path(message.attachment_path)
        if not path.is_file():
            raise NotFoundError("The attachment file is missing.")
        return message.attachment_name or path.name, path

    def _require(self, conversation_id: str) -> ConversationRecord:
        record = self.metadata.get_conversation(conversation_id)
        if record is None:
            raise NotFoundError(f"Conversation '{conversation_id}' does not exist.")
        return record
