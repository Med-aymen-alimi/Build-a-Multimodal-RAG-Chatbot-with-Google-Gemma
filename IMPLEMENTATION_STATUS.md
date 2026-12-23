# Implementation status

As of 2026-12-23. "Verified (real)" means exercised with the real models on the
development machine; "Verified (doubles)" means covered by automated tests with
stand-ins for the models.

## What is implemented and verified

| Feature | Verification |
|---|---|
| PDF, TXT, DOCX ingestion with page numbers and chunking | Real |
| PNG ingestion with EmbeddingGemma 2 vision | Real |
| JPEG and WEBP validation | Doubles (format handling); not embedded with the real model |
| Custom text context | Real |
| Duplicate detection, replace | Real (skip on re-upload); replace: doubles |
| Re-index | Real |
| Delete with vector and file clean-up | Doubles; real for one text document |
| Text-to-text and text-to-image retrieval | Real |
| Gemma 4 answers, llama.cpp runtime | Real |
| Grounded mode with citations and source previews | Real |
| General chat mode | Real |
| Image attached in chat, and follow-ups | Real |
| Conversation history (create, continue, view, delete) | Real |
| REST API and OpenAPI docs | Real and doubles |
| Streamlit UI: welcome, chat, attachments, library, narrow layout | Real, checked in Edge |
| SQLite and ChromaDB persistence | Real |

## Partly verified

| Feature | What is missing |
|---|---|
| **Transformers runtime** (the default, reference weights) | Code path verified with the real processor, tokenizer and config on a tiny random network. **The 10 GB weights were never loaded**: about 11.4 GB of memory is needed and the machine had about 9 GB free. Answer quality and speed on this runtime are unknown. |
| Uploading through the UI's "Upload files" and "Add text" forms | "Add text" and buttons covered by UI tests; the file picker on the Knowledge base page was not driven in a browser. The same API calls are tested. |

## Test results

* `pytest`: **74 passed**
* `pytest -m models`: **4 passed**
* Evaluation: see [docs/10](docs/10_TESTING_AND_EVALUATION.md). Small and tuned
  on its own questions.

## Incomplete or not built

* Semantic groundedness is **not evaluated**.
* No OCR, image generation, audio, video, streaming, re-ranking, authentication
  or database migrations.
* Follow-up questions are not rewritten before retrieval.

## Known behaviour to expect

* About 1 in 10 on-topic unanswerable questions got an evasive answer labelled
  `grounded` instead of a refusal.
* A new attachment is answered from the image only; combine it with your
  documents in a follow-up.
* On follow-ups about an attached image, the small model may still cite wrongly.

## Hardware notes

Development machine: i5-10210U, 20 GB RAM, NVIDIA MX130 2 GB (not used). The
machine runs the `llama_cpp` runtime comfortably: about 7 GB peak memory, median
answer 7 s.

## How to run it

Follow the [README](README.md). With the `llama_cpp` runtime set in `.env`, run
these in three terminals with the virtual environment active:

```bash
python scripts/run_llama_server.py
uvicorn backend.main:create_app --factory --port 8000
streamlit run frontend/app.py
```

Then open <http://127.0.0.1:8501>.
