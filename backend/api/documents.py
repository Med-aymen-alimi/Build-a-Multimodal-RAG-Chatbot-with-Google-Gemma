"""Document endpoints (PDF, TXT, DOCX)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, Response, UploadFile

from backend.api.deps import ContainerDep, read_upload
from backend.database.schemas import DocumentRecord

router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.post("/upload", response_model=DocumentRecord, status_code=201)
def upload_document(
    container: ContainerDep,
    file: Annotated[UploadFile, File()],
    replace: Annotated[bool, Form(description="Re-index if already present")] = False,
) -> DocumentRecord:
    name, data = read_upload(file, container.settings.max_upload_bytes)
    return container.ingestion.ingest_document(name, data, replace=replace)


@router.get("", response_model=list[DocumentRecord])
def list_documents(container: ContainerDep) -> list[DocumentRecord]:
    return container.metadata.list_documents(kind="file")


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: str, container: ContainerDep) -> Response:
    container.ingestion.delete_document(document_id, kind="file")
    return Response(status_code=204)
