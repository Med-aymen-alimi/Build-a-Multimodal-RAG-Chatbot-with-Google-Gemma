# 12. Development guide

## Set-up

```bash
python -m venv .venv                      # Python 3.11 or 3.12
.venv\Scripts\activate                    # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt           # or requirements.lock.txt for exact versions
python scripts/initialize_database.py
pytest
```

## Daily loop

```bash
uvicorn backend.main:create_app --factory --port 8000 --reload
streamlit run frontend/app.py
python scripts/run_llama_server.py        # llama_cpp backend only
```

`--reload` restarts the backend on code changes, which also unloads the models.

## Conventions

* Typed Python; Pydantic models at boundaries.
* Route handlers stay thin and synchronous.
* Raise an `AppError` subclass; the app turns it into the error format.
* Only `backend/models/` imports `torch`, `transformers` or
  `sentence_transformers`, and imports them lazily so tests start fast.
* Only `IngestionService` writes knowledge-base content.
* Never add a silent fallback to another model.

## Common changes

**A new document type.** Add a loader and a signature check in
`ingestion/document_loader.py`, add the extension to `DOCUMENT_TYPES`, then to
the frontend's `DOCUMENT_EXTENSIONS`, and add a test.

**Another generation runtime.** Implement `generate(turns)` and `status()` in
`models/generation_model.py`, add the value to `generation_backend` in
`core/config.py`. Pass images as pixels.

**Different chunking.** Change `ingestion/text_chunker.py`, re-index, and compare
retrieval metrics before and after.

**A schema change.** Update `database/metadata_store.py` and `schemas.py`, bump
`SCHEMA_VERSION`, and reset the data folder (there are no migrations).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `No llama-server is ready` | Start `python scripts/run_llama_server.py` and wait for it to report that it is listening |
| `llama-server is serving … not …` | Another model is on that port. Stop it or change `KA_LLAMA_SERVER_URL`. |
| Process killed, or the machine freezes while loading Gemma | Not enough memory for BF16. Use `KA_GENERATION_BACKEND=llama_cpp`. |
| Disk fills up | Models go to the Hugging Face cache, on `C:` by default. Set `HF_HOME`. |
| `UserWarning … symlinks` on Windows | Harmless; the cache uses more space |
| Every question says "not enough information" | Check the stats in the sidebar, then lower the thresholds and run the evaluation |
| Upload says `No extractable text` | Scanned PDF. Upload the pages as images. |
| `Cannot reach the backend` | Start uvicorn, or set `KA_BACKEND_URL` |
| First request is very slow | The model is loading |

Logs: `data/logs/backend.log`.
