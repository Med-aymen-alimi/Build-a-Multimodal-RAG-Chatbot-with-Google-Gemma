"""The frontend's only route to the backend: the REST API."""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_URL = os.environ.get("KA_BACKEND_URL", "http://127.0.0.1:8000")
# Local CPU inference and embedding of large files are slow.
TIMEOUT = httpx.Timeout(1800, connect=5)


class ApiError(Exception):
    def __init__(self, message: str, status: int | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code


class ApiClient:
    def __init__(self, base_url: str = DEFAULT_URL) -> None:
        self.base_url = base_url
        self._client = httpx.Client(base_url=base_url, timeout=TIMEOUT)

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.ConnectError as error:
            raise ApiError(f"Cannot reach the backend at {self.base_url}. Is it running?") from error
        except httpx.HTTPError as error:
            raise ApiError(f"Request failed: {error!r}") from error
        if response.is_error:
            try:
                body = response.json()["error"]
                raise ApiError(body["message"], response.status_code, body["code"])
            except (ValueError, KeyError, TypeError):
                raise ApiError(f"HTTP {response.status_code}", response.status_code) from None
        return response

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        return self._request(method, path, **kwargs).json()

    # --- Chat ------------------------------------------------------------

    def chat(
        self,
        message: str,
        mode: str,
        conversation_id: str | None,
        top_k_text: int,
        top_k_images: int,
        image: tuple[str, bytes] | None = None,
    ) -> dict:
        data = {
            "message": message,
            "mode": mode,
            "top_k_text": str(top_k_text),
            "top_k_images": str(top_k_images),
        }
        if conversation_id:
            data["conversation_id"] = conversation_id
        files = {"image": image} if image else None
        return self._json("POST", "/api/chat", data=data, files=files)

    def conversations(self) -> list[dict]:
        return self._json("GET", "/api/conversations")

    def conversation(self, conversation_id: str) -> dict:
        return self._json("GET", f"/api/conversations/{conversation_id}")

    def delete_conversation(self, conversation_id: str) -> None:
        self._request("DELETE", f"/api/conversations/{conversation_id}")

    def attachment(self, message_id: str) -> bytes:
        return self._request("GET", f"/api/messages/{message_id}/attachment").content

    # --- Knowledge base ----------------------------------------------------

    def upload_document(self, name: str, data: bytes, replace: bool = False) -> dict:
        return self._upload("/api/documents/upload", name, data, replace)

    def upload_image(self, name: str, data: bytes, replace: bool = False) -> dict:
        return self._upload("/api/images/upload", name, data, replace)

    def _upload(self, path: str, name: str, data: bytes, replace: bool) -> dict:
        return self._json(
            "POST", path, files={"file": (name, data)}, data={"replace": str(replace).lower()}
        )

    def documents(self) -> list[dict]:
        return self._json("GET", "/api/documents")

    def images(self) -> list[dict]:
        return self._json("GET", "/api/images")

    def contexts(self) -> list[dict]:
        return self._json("GET", "/api/context")

    def image_file(self, image_id: str) -> bytes:
        return self._request("GET", f"/api/images/{image_id}/file").content

    def add_context(self, title: str, text: str) -> dict:
        return self._json("POST", "/api/context", json={"title": title, "text": text})

    def delete(self, kind: str, item_id: str) -> None:
        """``kind`` is 'documents', 'images' or 'context'."""
        self._request("DELETE", f"/api/{kind}/{item_id}")

    def reindex(
        self, document_ids: list[str] | None = None, image_ids: list[str] | None = None
    ) -> dict:
        body = {"document_ids": document_ids, "image_ids": image_ids}
        return self._json("POST", "/api/knowledge-base/reindex", json=body)

    def stats(self) -> dict:
        return self._json("GET", "/api/knowledge-base/stats")

    def health(self) -> dict:
        return self._json("GET", "/api/health")
