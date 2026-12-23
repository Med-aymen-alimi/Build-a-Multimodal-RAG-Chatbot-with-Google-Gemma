# 7. API reference

Base URL `http://127.0.0.1:8000`. Interactive documentation: `/docs`
(OpenAPI schema at `/openapi.json`). There is no authentication; keep the server
on localhost.

## Chat

### `POST /api/chat`

`multipart/form-data` (or URL-encoded when there is no image).

| Field | Type | Default | Meaning |
|---|---|---|---|
| `message` | string | required | Up to 8,000 characters |
| `mode` | `knowledge` \| `general` | `knowledge` | |
| `conversation_id` | string | new conversation | |
| `top_k_text` | 0–20 | config | |
| `top_k_images` | 0–10 | config | |
| `image` | file | none | PNG, JPEG or WEBP to ask about. That turn does no retrieval. |

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -F "message=What does error code E-17 mean?" -F "mode=knowledge"
```

Response:

```json
{
  "conversation_id": "…",
  "used_model": true,
  "user_message": {"id": "…", "role": "user", "content": "…"},
  "assistant_message": {
    "content": "… [1]",
    "grounding": "grounded",
    "latency_ms": 12345,
    "sources": [{
      "label": 1, "modality": "text", "source_id": "…", "chunk_id": "…",
      "filename": "sprig4_operations.txt", "title": "sprig4_operations",
      "kind": "file", "page_number": null, "chunk_index": 1,
      "score": 0.68, "excerpt": "…", "cited": true
    }]
  }
}
```

`used_model: false` means the text is a fixed notice and Gemma was not called.

### Conversations

| Method and path | Result |
|---|---|
| `GET /api/conversations` | List, most recently used first |
| `GET /api/conversations/{id}` | Conversation with all messages |
| `DELETE /api/conversations/{id}` | `204`; removes messages and attachments |
| `GET /api/messages/{id}/attachment` | The image attached to a message |

## Documents

| Method and path | Body | Result |
|---|---|---|
| `POST /api/documents/upload` | `file`, optional `replace` | `201` document record |
| `GET /api/documents` | | Uploaded files with status and chunk count |
| `DELETE /api/documents/{id}` | | `204` |

## Images

| Method and path | Body | Result |
|---|---|---|
| `POST /api/images/upload` | `file`, optional `replace` | `201` image record |
| `GET /api/images` | | Indexed images |
| `GET /api/images/{id}/file` | | The original file |
| `DELETE /api/images/{id}` | | `204` |

## Custom context

| Method and path | Body | Result |
|---|---|---|
| `POST /api/context` | JSON `{"title", "text"}` | `201` record with `kind: "context"` |
| `GET /api/context` | | Entries including their text |
| `DELETE /api/context/{id}` | | `204` |

## Knowledge base and health

| Method and path | Result |
|---|---|
| `GET /api/knowledge-base/stats` | Counts of documents, context entries, images, chunks, failures, vectors |
| `POST /api/knowledge-base/reindex` | Optional JSON `{"document_ids": [], "image_ids": []}`; with no body, everything. Returns counts and per-item failures. |
| `GET /api/health` | `status` (`ok`/`degraded`), model status and effective settings. Loads nothing. |

## Errors

```json
{"error": {"code": "duplicate_content", "message": "…", "details": {"existing_id": "…"}}}
```

| Status | `code` | When |
|---|---|---|
| 400 | `invalid_input` | Empty message or file, unusable filename |
| 404 | `not_found` | Unknown ID |
| 409 | `duplicate_content` | Identical content already indexed |
| 413 | `file_too_large` | Over the upload, pixel or text limit |
| 415 | `unsupported_file_type` | Wrong extension, or content does not match it |
| 422 | `ingestion_failed` / `invalid_request` | Unreadable content / invalid parameters |
| 500 | `internal_error` | Unexpected; details only in the log |
| 503 | `model_unavailable` | A model cannot load or respond |
