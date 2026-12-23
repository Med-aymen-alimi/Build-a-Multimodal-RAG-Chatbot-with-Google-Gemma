# 2. System architecture

## Overall

```mermaid
flowchart LR
    user([User]) --> ui[Streamlit frontend<br/>:8501]
    ui -- REST / HTTP --> api[FastAPI backend<br/>:8000]

    subgraph backend[Backend process]
        api --> ing[IngestionService]
        api --> rag[RagService]
        api --> conv[ConversationService]
        rag --> ret[Retriever]
        ing --> emb[EmbeddingGemma 2]
        ret --> emb
        rag --> gen[Gemma 4 client]
    end

    ing --> files[(Local files<br/>originals)]
    ing --> sql[(SQLite<br/>metadata, chunk text,<br/>conversations)]
    ing --> chroma[(ChromaDB<br/>vectors + IDs)]
    ret --> chroma
    ret --> sql
    conv --> sql
    conv --> files

    gen -- "KA_GENERATION_BACKEND=transformers" --> hf[Gemma 4 E2B IT<br/>in process]
    gen -- "KA_GENERATION_BACKEND=llama_cpp" --> llama[llama-server :8080<br/>official QAT q4_0 GGUF]
```

## Frontend and backend communication

The frontend holds no business logic and opens no database. Everything goes
through the REST API.

```mermaid
sequenceDiagram
    participant U as User
    participant S as Streamlit
    participant A as FastAPI
    participant D as SQLite / Chroma / files

    U->>S: open page
    S->>A: GET /api/conversations, /knowledge-base/stats, /health
    A->>D: read
    A-->>S: JSON
    U->>S: upload a file
    S->>A: POST /api/documents/upload (multipart)
    A->>D: store file, rows, vectors
    A-->>S: 201 record, or an error object
    U->>S: ask a question
    S->>A: POST /api/chat (multipart: message, mode, optional image)
    A-->>S: conversation_id, answer, grounding, sources
    S->>A: GET /api/images/{id}/file (preview of a retrieved image)
    A-->>S: image bytes
```

Errors always have one shape: `{"error": {"code", "message", "details"}}`.

## Layers and code

| Layer | Path | Responsibility |
|---|---|---|
| Routes | `backend/api/` | Parse the request, call one service, return. No logic. |
| Services | `backend/services/`, `backend/ingestion/ingestion_service.py` | Workflows and consistency rules |
| RAG | `backend/rag/` | Retrieval, prompt construction, grounding label |
| Models | `backend/models/` | The only code that talks to the Gemma models |
| Storage | `backend/database/` | SQLite, ChromaDB, shared schemas |
| Core | `backend/core/` | Configuration, errors, logging, wiring |
| UI | `frontend/` | Streamlit views and an HTTP client |

`backend/core/container.py` builds the objects once. Tests pass their own
embedder and generator into the same factory.

## Concurrency

Route handlers are synchronous functions, which FastAPI runs in a thread pool,
so a slow generation does not block health checks. A lock in each model wrapper
and in the ingestion service serializes work that must not overlap. Run **one**
backend process: SQLite and Chroma are used as local embedded databases.

## Start-up

Models load on first use, so the API starts in seconds and `/api/health` never
triggers a load. The first upload and the first question are therefore slower.
