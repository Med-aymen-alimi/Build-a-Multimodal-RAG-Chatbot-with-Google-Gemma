# 8. Database and storage

## Three stores, three responsibilities

| Store | Holds | Never holds |
|---|---|---|
| Local files (`data/`) | Original uploads and chat attachments | |
| SQLite (`data/metadata.sqlite3`) | Metadata, chunk text, conversations | Binary files |
| ChromaDB (`data/chroma/`) | Vectors and the IDs to look up in SQLite | Documents or images |

## SQLite

```mermaid
erDiagram
    documents ||--o{ chunks : "has (cascade)"
    conversations ||--o{ messages : "has (cascade)"

    documents {
        text id PK
        text kind "file | context"
        text title
        text filename
        text file_type
        text file_path
        text file_hash UK "SHA-256"
        int size_bytes
        int page_count
        int chunk_size
        int chunk_overlap
        text status "pending | indexed | failed"
        text error_message
        text created_at
        text indexed_at
    }
    chunks {
        text id PK
        text document_id FK
        int chunk_index
        int page_number
        text text
        text created_at
    }
    images {
        text id PK
        text filename
        text file_type
        text file_path
        text file_hash UK
        int size_bytes
        int width
        int height
        text status
        text error_message
        text created_at
        text indexed_at
    }
    conversations {
        text id PK
        text title
        text created_at
        text updated_at
    }
    messages {
        text id PK
        text conversation_id FK
        int seq
        text role
        text content
        text mode
        text grounding
        text sources_json
        text attachment_name
        text attachment_path
        int latency_ms
        text created_at
    }
```

Ingestion status lives on the `documents` and `images` rows. Custom context
entries are `documents` rows with `kind='context'`. Foreign keys are on and the
journal is in WAL mode.

`sources_json` is a snapshot of what an answer used. Deleting a document keeps
old conversations readable; their image previews then say the image is gone.

## ChromaDB

| Collection | Vector ID | Metadata |
|---|---|---|
| `text_768d` | chunk ID | `source_id` (document), `chunk_index` |
| `image_768d` | image ID | `source_id` (image) |

Cosine space. The dimension is part of the name, so changing
`KA_EMBEDDING_DIM` starts empty collections; run a re-index afterwards.

## Resetting

Stop the backend, delete `data/metadata.sqlite3*`, `data/chroma/`,
`data/documents/`, `data/images/` and `data/attachments/`, then start it again.
`data/samples/` can stay.

`SCHEMA_VERSION` is recorded in `PRAGMA user_version`. There are no migrations
yet: a schema change needs a reset.
