# Technical decisions

Verified on 2026-12-23 against the sources listed at the end. Where a source did
not state something, this file says so.

## 1. Model verification

| | Generation | Embedding |
|---|---|---|
| Identifier | `google/gemma-4-E2B-it` | `google/embeddinggemma-2` |
| Exists / gated | Yes / not gated | Yes / not gated |
| Licence (model card) | Apache 2.0 | Apache 2.0 |
| Revision inspected | `4adf15748de9` | `f9972ac22e69` |
| Weights on the Hub | 10.25 GB (BF16) | 1.49 GB |
| Architecture in `transformers` | `gemma4` | `embedding_gemma2` |
| Loading API used | `AutoProcessor` + `AutoModelForMultimodalLM` | `SentenceTransformer` |

Both architectures were confirmed present in the installed `transformers 5.27.1`
source, not only in the documentation.

### EmbeddingGemma 2 facts that shape the code

* **Never use float16.** The card states it produces NaN or silently degraded
  vectors. The setting only accepts `float32` or `bfloat16`; the default is
  `float32`, which the card recommends for most CPUs.
* **Only the needed encoders are loaded:** `config_kwargs={"audio_config": None}`
  gives the 440M-parameter text + vision configuration.
* **Queries** use `prompt_name="SearchQuery"`
  (`task: search result | query: …`).
* **Documents** use `title: {title} | text: {chunk}`. `prompt_name="Document"`
  would set `title: none`, so the title is formatted by hand, as the card shows.
* **Images** are passed as `{"image": …}` with **no prompt**. The model card says
  so. One Transformers documentation example applies a document prompt to image
  rows; we follow the model card.
* Output is 768-d (Matryoshka: 512/256/128), context 8,192 tokens.
* `sentence-transformers>=6.1.0` is required.
* The sources give **no similarity thresholds**, so they must be measured.

### Gemma 4 facts that shape the code

* System, user and assistant roles; images go before text.
* Recommended sampling: `temperature=1.0, top_p=0.95, top_k=64`. Kept as the
  default; lower `KA_TEMPERATURE` if you want less variation.
* Thinking mode is disabled (`enable_thinking=False`) to keep CPU latency down.
* The processor accepts `{"type": "image", "image": <PIL image>}`.
* It does not generate images. Audio and video are out of scope here.

## 2. Hardware and the two runtimes

Google lists about **11.4 GB** of memory for Gemma 4 E2B at BF16, **5.7 GB** at
8-bit and **2.9 GB** at Q4_0.

The development machine is an Intel i5-10210U laptop (4 cores), 20 GB RAM, with
an NVIDIA MX130 (2 GB) that is too small to help.

| `KA_GENERATION_BACKEND` | What runs | When to use |
|---|---|---|
| `transformers` (default) | `google/gemma-4-E2B-it`, the reference weights | ≥ 16 GB RAM with ~12 GB free, or a suitable GPU |
| `llama_cpp` | `google/gemma-4-E2B-it-qat-q4_0-gguf` + its `mmproj`, served by `llama-server` | Low-memory or CPU-only machines |

The second option is **the same model**, quantization-aware trained and published
by Google. It is not a substitute model, and it is never chosen automatically:
you set it. The backend also checks that the server is serving the configured
file and refuses otherwise. Quantized output can differ from BF16 output.

Why `llama-server` and not `llama-cpp-python`: it ships prebuilt Windows
binaries (no compiler needed) and supports image input through the official
projector file. The release is pinned (`b13660`).

### Confirmed by running (2026-12-23)

* `SentenceTransformer` loads the text + vision configuration on CPU with no
  audio packages installed.
* `llama-server b13660` serves the official GGUF with its projector and reports
  multimodal capability; `--reasoning off` disables thinking.
* Gemma 4 E2B (Q4_0) read labels and values from the sample diagrams and chart.
* Not confirmed: the BF16 weights through Transformers (not enough free memory).

## 3. Architecture decisions

| Decision | Reason |
|---|---|
| Two Chroma collections (text, image), cosine | Text-to-text and text-to-image scores are on different scales. One ranked list would let text crowd out images. |
| Separate threshold per modality | Same reason. |
| SQLite holds chunk text; Chroma holds vectors + IDs | One source of truth; no documents stored as vector metadata. |
| Custom context is a `documents` row with `kind='context'` | Same pipeline, no duplicated code or tables. |
| Chunks never cross PDF pages | Every citation has one exact page number. |
| Character-based chunking (1000 / 150) | Simple, predictable, far below the 8,192-token limit. |
| SHA-256 for duplicate detection | Identifies identical content regardless of name. |
| Files saved under generated IDs | User filenames are never used as paths. |
| No model call when nothing passes the threshold | A fixed notice cannot hallucinate. It is flagged `used_model=false`. |
| Grounding label derived from citations | "Grounded" requires retrieved sources **and** a citation. It is not a proof of faithfulness. |
| Knowledge-mode history excludes general-mode turns | Ungrounded answers must not leak into grounded ones. |
| Chat attachments are not indexed | Direct image understanding and image retrieval are different workflows. |
| No retrieval on the turn that attaches an image | With both, Gemma cited an unrelated passage for what it saw in the picture, even when told not to. |
| Model is asked for `NOT_FOUND` when sources are insufficient | It reworded a required sentence, so refusals were mislabelled as grounded. |
| Thresholds: text 0.60, image 0.65 | Measured on the sample set (see docs/05). Not held out. |
| Synchronous ingestion in a thread pool | A job queue is more than this MVP needs. |
| No agent or RAG framework | The point of the project is to show the pipeline itself. |

## 4. Not built, on purpose

OCR (Gemma 4 reads text in images it is given, but image *retrieval* relies only
on the image embedding), image generation, audio, video, authentication,
streaming responses, and re-ranking.

## Sources

* <https://huggingface.co/google/gemma-4-E2B-it>
* <https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf>
* <https://huggingface.co/google/embeddinggemma-2>
* <https://huggingface.co/docs/transformers/en/model_doc/gemma4>
* <https://huggingface.co/docs/transformers/en/model_doc/embedding_gemma2>
* <https://developers.googleblog.com/embeddinggemma-2-the-developer-guide/>
* <https://ai.google.dev/gemma/docs/core> (memory table, read through a search result)
* <https://github.com/ggml-org/llama.cpp/releases>
