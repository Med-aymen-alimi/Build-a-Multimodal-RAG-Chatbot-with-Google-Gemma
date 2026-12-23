# 3. The Gemma models

## Generative and embedding models do different jobs

| | Embedding model | Generative model |
|---|---|---|
| Input | Text or an image | A conversation with text and images |
| Output | A fixed-length vector | New text, token by token |
| Good for | "Which of these is about X?" | "Explain X using this" |
| Cost per item | Low; computed once and stored | High; computed for every answer |
| Here | EmbeddingGemma 2 | Gemma 4 E2B IT |

A generative model cannot search a large library: it would have to read all of
it for every question. An embedding model cannot write an explanation: its
output is only numbers. RAG uses the cheap one to choose what the expensive one
reads.

## Gemma 4 E2B IT

* Identifier: `google/gemma-4-E2B-it`; Apache 2.0; not gated.
* The smallest Gemma 4 size. Takes text and images (the model also supports
  audio, unused here) and generates **text only**. It does not generate images.
* Used here for: grounded answers, general chat, and reading images.
* Settings: thinking mode off; `temperature=1.0, top_p=0.95, top_k=64` as the
  model card recommends.

```python
processor = AutoProcessor.from_pretrained("google/gemma-4-E2B-it")
model = AutoModelForMultimodalLM.from_pretrained("google/gemma-4-E2B-it", dtype="auto")
inputs = processor.apply_chat_template(
    messages, tokenize=True, return_dict=True, return_tensors="pt",
    add_generation_prompt=True, enable_thinking=False,
)
```

Image blocks in `messages` are `{"type": "image", "image": <PIL.Image>}`.

### Two runtimes, one model

| Runtime | Weights | Approx. memory (Google's figures) |
|---|---|---|
| `transformers` | `google/gemma-4-E2B-it`, BF16 | 11.4 GB |
| `llama_cpp` | `google/gemma-4-E2B-it-qat-q4_0-gguf` + `mmproj` | 2.9 GB |

The GGUF is Google's own quantization-aware-trained build. Quantization still
changes the numbers, so the two runtimes can give different answers.

## EmbeddingGemma 2

* Identifier: `google/embeddinggemma-2`; Apache 2.0; not gated.
* 740M parameters in total; this project loads the 440M text + vision part.
* 768-dimensional output (can be truncated to 512, 256 or 128), 8,192-token
  context shared across modalities.
* Text takes a short task prefix; images take none. See
  [Multimodal embeddings](05_MULTIMODAL_EMBEDDINGS.md).
* Do not run it in float16.

## Why both

```mermaid
flowchart LR
    q[Question] --> e[EmbeddingGemma 2<br/>find]
    e --> m[matching passages<br/>and original images]
    m --> g[Gemma 4<br/>read and explain]
    q --> g
    g --> a[Answer with citations]
```

## Official documentation

* [Gemma 4 E2B IT model card](https://huggingface.co/google/gemma-4-E2B-it)
* [Gemma 4 in Transformers](https://huggingface.co/docs/transformers/en/model_doc/gemma4)
* [Gemma 4 QAT q4_0 GGUF](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf)
* [Gemma overview and memory requirements](https://ai.google.dev/gemma/docs/core)
* [EmbeddingGemma 2 model card](https://huggingface.co/google/embeddinggemma-2)
* [EmbeddingGemma 2 in Transformers](https://huggingface.co/docs/transformers/en/model_doc/embedding_gemma2)
* [EmbeddingGemma 2 developer guide](https://developers.googleblog.com/embeddinggemma-2-the-developer-guide/)
