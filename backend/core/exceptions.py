"""Application errors. Each carries the HTTP status the API should return."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InvalidInputError(AppError):
    status_code = 400
    code = "invalid_input"


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class DuplicateContentError(AppError):
    status_code = 409
    code = "duplicate_content"


class FileTooLargeError(AppError):
    status_code = 413
    code = "file_too_large"


class UnsupportedFileTypeError(AppError):
    status_code = 415
    code = "unsupported_file_type"


class IngestionError(AppError):
    """The file was accepted but its content could not be processed."""

    status_code = 422
    code = "ingestion_failed"


class ModelUnavailableError(AppError):
    status_code = 503
    code = "model_unavailable"
