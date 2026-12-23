# 9. Configuration

Settings come from environment variables, or from `.env` in the project root.
Copy `.env.example` to `.env`. An environment variable wins over `.env`.
Invalid values stop the backend at start-up with a message. No credentials are
needed.

## Models

| Variable | Default | Notes |
|---|---|---|
| `KA_GENERATION_BACKEND` | `transformers` | or `llama_cpp` |
| `KA_GENERATION_MODEL_ID` | `google/gemma-4-E2B-it` | A local path to the same model also works |
| `KA_GENERATION_DTYPE` | `auto` | `bfloat16`, `float32` (float32 needs about twice the memory) |
| `KA_GENERATION_DEVICE` | `auto` | `cpu`, `cuda` |
| `KA_LLAMA_SERVER_URL` | `http://127.0.0.1:8080` | |
| `KA_GGUF_REPO_ID` | `google/gemma-4-E2B-it-qat-q4_0-gguf` | |
| `KA_GGUF_MODEL_FILE` / `KA_GGUF_MMPROJ_FILE` | official file names | |
| `KA_GENERATION_TIMEOUT_S` | `900` | |
| `KA_MAX_NEW_TOKENS` | `512` | Longer answers cost proportionally more time |
| `KA_TEMPERATURE` / `KA_TOP_P` / `KA_TOP_K_SAMPLING` | `1.0` / `0.95` / `64` | Model card values |
| `KA_EMBEDDING_MODEL_ID` | `google/embeddinggemma-2` | |
| `KA_EMBEDDING_DEVICE` | `cpu` | |
| `KA_EMBEDDING_DTYPE` | `float32` | `bfloat16` on hardware with native support. `float16` is rejected. |
| `KA_EMBEDDING_DIM` | `768` | Re-index after changing |
| `KA_EMBEDDING_BATCH_SIZE` | `8` | |
| `HF_HOME` | Hugging Face default | Model cache location |

## Ingestion and retrieval

| Variable | Default | Notes |
|---|---|---|
| `KA_CHUNK_SIZE` / `KA_CHUNK_OVERLAP` | `1000` / `150` | Characters; re-index after changing |
| `KA_TOP_K_TEXT` / `KA_TOP_K_IMAGES` | `4` / `2` | Also adjustable per request and in the sidebar |
| `KA_TEXT_SCORE_THRESHOLD` | `0.60` | Cosine similarity |
| `KA_IMAGE_SCORE_THRESHOLD` | `0.65` | Cosine similarity |
| `KA_MAX_CONTEXT_CHARS` | `8000` | Text sources per prompt |
| `KA_HISTORY_LIMIT` | `6` | Messages of short-term context |
| `KA_MAX_UPLOAD_MB` | `25` | Match `maxUploadSize` in `.streamlit/config.toml` |
| `KA_MAX_IMAGE_PIXELS` | `40000000` | |
| `KA_MAX_CONTEXT_TEXT_CHARS` | `100000` | |
| `KA_DATA_DIR` | `data` | |
| `KA_LOG_LEVEL` | `INFO` | Log file: `data/logs/backend.log` |

The frontend reads `KA_BACKEND_URL` (default `http://127.0.0.1:8000`) from its
process environment.

## Profiles

Enough memory, reference weights:

```ini
KA_GENERATION_BACKEND=transformers
```

Low memory or CPU only:

```ini
KA_GENERATION_BACKEND=llama_cpp
HF_HOME=.hf_cache
```

With an NVIDIA GPU, install a CUDA build of PyTorch from
[pytorch.org](https://pytorch.org/get-started/locally/) and set
`KA_GENERATION_DEVICE=cuda` and `KA_EMBEDDING_DEVICE=cuda`. **GPU execution has
not been tested in this project.**
