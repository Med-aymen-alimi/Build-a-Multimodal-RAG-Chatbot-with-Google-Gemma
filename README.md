# Multimodal RAG Chatbot with Google Gemma

**Ask questions about your documents _and pictures_, and get answers with sources, running on your own machine.**

![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-1a73e8)
![Gemma 4 E2B IT](https://img.shields.io/badge/generation-Gemma%204%20E2B%20IT-188038)
![EmbeddingGemma 2](https://img.shields.io/badge/embeddings-EmbeddingGemma%202-f9ab00)
![License MIT](https://img.shields.io/badge/code-MIT-d93025)

**Lumen** is a small, complete Retrieval-Augmented Generation (RAG) application.
**EmbeddingGemma 2** finds the relevant text and images; **Gemma 4** reads the
passages and the **original images** and writes the answer. It is meant to be
read, run and extended.

![A text question retrieves a chart, and Gemma 4 reads the value from it](docs/images/chart_answer.png)

## Features

* Index **PDF** (with page numbers), **TXT**, **DOCX**, **PNG**, **JPEG**, **WEBP** and typed text
* One question retrieves **both text passages and images**
* **Knowledge Base** mode with citations, and a clearly separate **General Chat** mode
* Ask about an **image attached in the chat**
* Conversation history, duplicate detection, re-indexing and deletion
* FastAPI REST API with OpenAPI docs, and a Streamlit interface
* Two runtimes for the same generative model, for large and small machines

## How it works

```mermaid
flowchart LR
    subgraph ingest[Upload]
        f[Documents and images] --> e1[EmbeddingGemma 2]
        e1 --> v[(ChromaDB<br/>vectors + IDs)]
        f --> o[(SQLite and files<br/>originals)]
    end
    subgraph ask[Question]
        q[Your question] --> e2[EmbeddingGemma 2]
        e2 --> v
        v -- matching IDs --> o
        o -- original text and images --> g[Gemma 4 E2B IT]
        q --> g
        g --> a[Answer with sources]
    end
```

1. **Ingest.** Documents are split into chunks. Each chunk and each image gets a vector. The originals are kept.
2. **Retrieve.** Your question becomes a vector and is compared with the stored ones. Weak matches are dropped.
3. **Look up.** Each matching ID leads back to the original text or image file.
4. **Generate.** Gemma 4 receives that text and those images, with instructions to use only them and cite them.

If nothing relevant is found, you are told so and the model is not asked to guess.

### Three things that are easy to get wrong

* **One embedding model handles both text and images.** EmbeddingGemma 2 has a
  separate vision encoder that turns a picture into "soft tokens", which the same
  transformer processes like words. Text and images land in one 768-number space.
* **Vectors are never decoded, and never sent to Gemma 4.** They only find an ID.
  The model receives the original text and the original pixels.
* **An image vector is not an understanding of the image.** It captures the
  general idea, not exact values. Reading the chart is Gemma 4's job.

More: [Multimodal embeddings](docs/05_MULTIMODAL_EMBEDDINGS.md) · [RAG pipeline](docs/06_RAG_PIPELINE.md)

## Technology

| Part | Choice |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI (REST) |
| Generation | [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) (Transformers, or llama.cpp with Google's [QAT q4_0 GGUF](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf)) |
| Embeddings | [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (Sentence Transformers, text + vision) |
| Vectors / metadata / files | ChromaDB / SQLite / local filesystem |

Both models are public: no Hugging Face token and no API key are needed.

## Quick start

### 1. Requirements

* Python 3.11 or 3.12
* About 2 GB of disk for Python packages, plus the models
* Memory, depending on the runtime:

| Runtime | Model download | Free RAM needed | Status |
|---|---|---|---|
| `llama_cpp` (recommended for laptops) | 1.5 + 4.4 GB | about 8 GB (7 GB peak measured) | Tested with the real models |
| `transformers` (reference weights) | 1.5 + 10.3 GB | about 14 GB (estimate) | Code path tested; full weights not run |

No GPU is required.

### 2. Install

```bash
git clone https://github.com/Med-aymen-alimi/Build-a-Multimodal-RAG-Chatbot-with-Google-Gemma.git
cd Build-a-Multimodal-RAG-Chatbot-with-Google-Gemma

python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # Linux/macOS: cp .env.example .env
```

### 3. Choose the runtime and get the models

For the low-memory runtime, set this in `.env`:

```ini
KA_GENERATION_BACKEND=llama_cpp
HF_HOME=.hf_cache
```

Then:

```bash
python scripts/setup_llama_cpp.py     # Windows; elsewhere install llama-server yourself
python scripts/download_models.py
```

For the reference runtime, keep `KA_GENERATION_BACKEND=transformers` and run only
`download_models.py`. All settings: [Configuration](docs/09_CONFIGURATION.md).

### 4. Run

Each in its own terminal, with the virtual environment active:

```bash
# Model server (llama_cpp runtime only)
python scripts/run_llama_server.py

# Backend: API docs at http://127.0.0.1:8000/docs
uvicorn backend.main:create_app --factory --port 8000

# Frontend: http://127.0.0.1:8501
streamlit run frontend/app.py
```

### 5. Try the sample data

With the backend running:

```bash
python scripts/ingest_sample_data.py
```

The samples describe a fictional greenhouse robot, the *Sprig-4*, so a correct
answer can only come from retrieval. Ask:

| Question | What it shows |
|---|---|
| How long does the Sprig-4 battery last? | Text retrieval with a citation |
| What does error code E-17 mean? | Exact lookup in a manual |
| According to the harvest chart, how much was harvested in April? | Text-to-image retrieval, then image reading |
| Show me the neural network architecture and explain it. | A diagram and a PDF page together |
| What is the retail price of a Sprig-4? | Not in the sources: it should say so |

Or through the API:

```bash
curl -X POST http://127.0.0.1:8000/api/chat -F "message=What does error code E-17 mean?"
```

## Screenshots

**A question about an attached image** (answered from the picture, not the knowledge base)

![Attached image question](docs/images/attached_image.png)

**Knowledge base management**

![Knowledge base library](docs/images/knowledge_base.png)

## Results

Measured on an Intel i5-10210U laptop, CPU only, with the `llama_cpp` runtime:

| Measure | Result |
|---|---|
| Relevant item ranked first | 12 of 12 answerable questions |
| Answer time, median / maximum | 7 s / 34 s |
| Image indexing | about 11 s per image |
| Declines a question the documents cannot answer (on-topic) | 9 of 10 tries |

These come from a **tiny sample set written by the developer and used to tune the
thresholds**. They show the pipeline works; they are not a quality benchmark.
Method and caveats: [Testing and evaluation](docs/10_TESTING_AND_EVALUATION.md).

## Testing

```bash
pytest                    # fast; test doubles replace the models
pytest -m models          # real weights (llama-server running for llama_cpp)
python tests/evaluation/run_evaluation.py             # retrieval metrics
python tests/evaluation/run_evaluation.py --generate  # plus answer metrics
```

## Project structure

```text
backend/        FastAPI app
  api/          routes
  ingestion/    loaders, chunking, indexing
  models/       EmbeddingGemma 2 and Gemma 4 wrappers
  rag/          retrieval, prompt, grounding label
  database/     SQLite and ChromaDB
  services/     conversations
frontend/       Streamlit app (talks to the API only)
scripts/        setup, model download, sample data
tests/          unit, integration, evaluation
docs/           documentation
data/samples/   sample knowledge base
```

## Limitations

* A small model: answers can be slow and wrong. About 1 in 10 unanswerable
  questions gets an evasive answer that is still labelled as grounded.
* A "grounded" label means a source was cited, not that the claim was proven.
* Retrieval is dense-only, with no re-ranking; follow-up questions are not rewritten.
* Images **inside** PDFs are not extracted. Upload a diagram as its own image.
* No OCR, image generation, audio or video.
* Local and single-user, with no authentication. Do not expose it to a network.

Details: [Limitations](docs/11_LIMITATIONS_AND_FUTURE_WORK.md).

## Future improvements

Hybrid search and re-ranking, follow-up query rewriting, figure extraction from
PDFs, optional OCR, streaming answers and a larger human-rated evaluation.

## Documentation

| | |
|---|---|
| [1. Project overview](docs/01_PROJECT_OVERVIEW.md) | [7. API reference](docs/07_API_REFERENCE.md) |
| [2. System architecture](docs/02_SYSTEM_ARCHITECTURE.md) | [8. Database schema](docs/08_DATABASE_SCHEMA.md) |
| [3. Gemma models](docs/03_GEMMA_MODELS.md) | [9. Configuration](docs/09_CONFIGURATION.md) |
| [4. Knowledge ingestion](docs/04_KNOWLEDGE_INGESTION.md) | [10. Testing and evaluation](docs/10_TESTING_AND_EVALUATION.md) |
| [5. Multimodal embeddings](docs/05_MULTIMODAL_EMBEDDINGS.md) | [11. Limitations and future work](docs/11_LIMITATIONS_AND_FUTURE_WORK.md) |
| [6. RAG pipeline](docs/06_RAG_PIPELINE.md) | [12. Development guide](docs/12_DEVELOPMENT_GUIDE.md) |

Also: [Technical decisions](TECHNICAL_DECISIONS.md) · [Implementation status](IMPLEMENTATION_STATUS.md)

## References

* [Gemma documentation](https://ai.google.dev/gemma/docs)
* [Gemma 4 E2B IT model card](https://huggingface.co/google/gemma-4-E2B-it)
* [EmbeddingGemma 2 model card](https://huggingface.co/google/embeddinggemma-2)
* [EmbeddingGemma 2 developer guide](https://developers.googleblog.com/embeddinggemma-2-the-developer-guide/)

## License

Code: [MIT](LICENSE). Model weights are Google's, under their own terms (Apache
2.0 according to their model cards). This project is not affiliated with or
endorsed by Google.
