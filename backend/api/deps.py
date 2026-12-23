"""Shared FastAPI dependencies and helpers."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request, UploadFile

from backend.core.container import Container
from backend.core.exceptions import FileTooLargeError, InvalidInputError


def get_container(request: Request) -> Container:
    return request.app.state.container


ContainerDep = Annotated[Container, Depends(get_container)]


def read_upload(upload: UploadFile, limit: int) -> tuple[str, bytes]:
    """Read an upload, stopping as soon as it exceeds ``limit`` bytes."""
    if not upload.filename:
        raise InvalidInputError("The upload has no filename.")
    data = upload.file.read(limit + 1)
    if len(data) > limit:
        raise FileTooLargeError(f"Files are limited to {limit // (1024 * 1024)} MB.")
    return upload.filename, data
