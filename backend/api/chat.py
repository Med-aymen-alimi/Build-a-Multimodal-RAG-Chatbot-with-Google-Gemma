"""Chat and conversation endpoints.

Handlers are plain ``def`` functions on purpose: FastAPI runs them in a thread
pool, so slow model inference does not block the event loop.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, Response, UploadFile
from fastapi.responses import FileResponse

from backend.api.deps import ContainerDep, read_upload
from backend.database.schemas import (
    ChatMode,
    ChatResponse,
    ConversationDetail,
    ConversationRecord,
)

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse, summary="Send a message")
def chat(
    container: ContainerDep,
    message: Annotated[str, Form(description="The user's question")],
    mode: Annotated[ChatMode, Form()] = "knowledge",
    conversation_id: Annotated[str | None, Form()] = None,
    top_k_text: Annotated[int | None, Form(ge=0, le=20)] = None,
    top_k_images: Annotated[int | None, Form(ge=0, le=10)] = None,
    image: Annotated[UploadFile | None, File(description="Image to ask about")] = None,
) -> ChatResponse:
    attachment = None
    if image is not None:
        attachment = read_upload(image, container.settings.max_upload_bytes)
    return container.rag.chat(
        message,
        mode,
        conversation_id=conversation_id or None,
        top_k_text=top_k_text,
        top_k_images=top_k_images,
        attachment=attachment,
    )


@router.get("/conversations", response_model=list[ConversationRecord])
def list_conversations(container: ContainerDep) -> list[ConversationRecord]:
    return container.conversations.list()


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: str, container: ContainerDep) -> ConversationDetail:
    return container.conversations.get(conversation_id)


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, container: ContainerDep) -> Response:
    container.conversations.delete(conversation_id)
    return Response(status_code=204)


@router.get("/messages/{message_id}/attachment", response_class=FileResponse)
def get_attachment(message_id: str, container: ContainerDep) -> FileResponse:
    name, path = container.conversations.attachment(message_id)
    return FileResponse(path, filename=name)
