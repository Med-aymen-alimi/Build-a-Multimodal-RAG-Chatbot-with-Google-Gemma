"""Knowledge-base image endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, Response, UploadFile
from fastapi.responses import FileResponse

from backend.api.deps import ContainerDep, read_upload
from backend.core.exceptions import NotFoundError
from backend.database.schemas import ImageRecord

router = APIRouter(prefix="/api/images", tags=["images"])


@router.post("/upload", response_model=ImageRecord, status_code=201)
def upload_image(
    container: ContainerDep,
    file: Annotated[UploadFile, File()],
    replace: Annotated[bool, Form(description="Re-index if already present")] = False,
) -> ImageRecord:
    name, data = read_upload(file, container.settings.max_upload_bytes)
    return container.ingestion.ingest_image(name, data, replace=replace)


@router.get("", response_model=list[ImageRecord])
def list_images(container: ContainerDep) -> list[ImageRecord]:
    return container.metadata.list_images()


@router.get("/{image_id}/file", response_class=FileResponse, summary="Download the original")
def get_image_file(image_id: str, container: ContainerDep) -> FileResponse:
    record = container.metadata.get_image(image_id)
    if record is None or not Path(record.file_path).is_file():
        raise NotFoundError(f"Image '{image_id}' does not exist.")
    return FileResponse(record.file_path, filename=record.filename)


@router.delete("/{image_id}", status_code=204)
def delete_image(image_id: str, container: ContainerDep) -> Response:
    container.ingestion.delete_image(image_id)
    return Response(status_code=204)
