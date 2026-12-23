# 10. Testing and evaluation

## Automated tests

```bash
pytest              # 74 tests, no model weights, about 20 s
pytest -m models    # 4 tests with real models (llama-server must be running)
```

| File | Covers |
|---|---|
| `tests/unit/test_documents.py` | PDF, TXT, DOCX extraction; chunk size, overlap, page boundaries |
| `tests/unit/test_images.py` | Formats, transparency, EXIF rotation, rejection, pixel limit |
| `tests/unit/test_storage.py` | SQLite cascade and ordering; Chroma ranking and deletion |
| `tests/unit/test_models.py` | Embedding input formats; llama.cpp payload; model mismatch; load failures (libraries mocked) |
| `tests/unit/test_prompt_builder.py` | Prompt order, citations, context budget, history, refusal detection |
| `tests/unit/test_metrics.py` | Metric definitions |
| `tests/integration/test_api.py` | Every workflow through HTTP, including failure paths |
| `tests/integration/test_frontend.py` | The real Streamlit script against the real API |
| `tests/integration/test_real_models.py` *(models)* | Real EmbeddingGemma 2 ranking; Gemma reading a chart |
| `tests/integration/test_transformers_backend.py` *(models)* | Transformers code path with the real processor and a tiny random network |

In the fast suite both models are test doubles (`tests/conftest.py`). The
application itself has no fake mode.

## Evaluation

```bash
python tests/evaluation/run_evaluation.py              # retrieval
python tests/evaluation/run_evaluation.py --generate   # + answers
```

The script ingests `data/samples` into a temporary directory and runs the 15
questions in `tests/evaluation/dataset.json`: 9 answered by text (including PDF
pages, custom text and one French question), 3 by images, 3 unanswerable. The
full report of the last run is in
`tests/evaluation/results/full_llama_cpp.json`.

### Read this before quoting the numbers

* The set is **tiny, easy, synthetic and written by the developer**.
* Similarity thresholds and two prompt rules were **tuned on these questions**.
  There is no held-out set.
* It is a smoke test that the pipeline works. It is **not** evidence of quality on
  your documents.
* Sampling uses temperature 1.0, so answers differ between runs.

### Measured on 2026-12-23

Intel i5-10210U (4 cores), 20 GB RAM, CPU only, Windows 10. Gemma 4 E2B IT as
official QAT q4_0 GGUF on llama.cpp `b13660`; EmbeddingGemma 2 in float32.

**Retrieval**

| Metric | Text (9 questions) | Image (3 questions) |
|---|---|---|
| Precision@1 | 1.00 | 1.00 |
| Precision@3 | 0.41 | 0.33 |
| Recall@1 | 1.00 | 1.00 |
| Recall@3 | 1.00 | 1.00 |
| Mean reciprocal rank | 1.00 | 1.00 |
| Relevant item passes threshold | 1.00 | 1.00 |

Precision@3 is bounded by the data: most questions have only one relevant file.
With three images in total, the image numbers mean very little.

Of the 3 unanswerable questions, thresholds alone filtered 1 (the off-topic one).

**Answers**

| Metric | Result | How it is measured |
|---|---|---|
| Answered without error | 15/15 | |
| Answer relevance | 1.00 | *Proxy*: expected keywords appear (12 answerable) |
| Source attribution | 1.00 | A relevant source is cited |
| Citation precision | 1.00 | Share of cited sources that are relevant |
| Groundedness, numeric support | 1.00 | *Proxy*: every number is found in the retrieved text or the question (text questions only) |
| Groundedness, semantic | **not evaluated** | Needs human or calibrated judge ratings |
| Declines unanswerable questions | 0.67 (2/3) | |

**Refusal, repeated.** The two on-topic unanswerable questions were asked 10
times each: **declined 9/10 both times**. The misses substituted a related fact
("Verdant Robotics is the company that developed the Sprig-4", or the budget
instead of the price) and were labelled `grounded`.

**Reading the diagram.** For "show me the architecture and explain it", the
answer listed the layers from the image in 4/5 runs before a prompt rule about
image sources, and 5/5 after. The sample is too small to claim an improvement.

**Latency and ingestion**

| Measure | Value |
|---|---|
| Ingestion success | 7/7 items |
| Text document ingestion | 0.3 – 1.3 s |
| Image ingestion | about 11 s; the first one 24 s (includes first use of the vision encoder) |
| Retrieval (median) | 0.17 s |
| Answer, median / maximum (model called) | 7 s / 34 s |

Answers involving an image are the slow ones, typically 10–20 s. llama-server
reuses cached prompt prefixes, so repeated questions are faster than first ones.
Peak memory observed: llama-server 4.3 GB, backend 2.5 GB, frontend 0.1 GB.

## Problems found by testing with real models

The fast suite passed while each of these was present.

| Observation | Fix |
|---|---|
| Guessed similarity thresholds (0.45 / 0.25) filtered nothing | Measured; set to 0.60 / 0.65 |
| Refusals reworded by the model were labelled `grounded` | Model returns a `NOT_FOUND` marker; narrow fallback for one-sentence refusals |
| An attached picture was "cited" to an unrelated PDF passage, despite instructions | No retrieval on the attaching turn; the image is labelled `[A]` on follow-ups |

## Not tested

* The Transformers runtime with the real 10 GB weights (memory), so **no quality
  or latency figures exist for BF16**.
* GPU execution, Linux, macOS, Python 3.11.
* Large document collections, concurrent users, adversarial documents.
