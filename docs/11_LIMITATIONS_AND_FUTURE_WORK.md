# 11. Limitations and future work

## Hardware, memory and speed

* Gemma 4 E2B needs about 11.4 GB of memory at BF16 and 2.9 GB at Q4_0 (Google's
  figures), plus roughly 2 GB for EmbeddingGemma 2 in float32 and the rest of the
  application.
* On a laptop CPU, answers take tens of seconds, and longer when images are in
  the prompt. See the measured latencies in
  [Testing and evaluation](10_TESTING_AND_EVALUATION.md).
* Models load on first use; the first upload and first question include that time.
* Image embedding is far slower than text embedding on CPU (seconds per image).
* GPU execution is untested.

## Retrieval

* Dense retrieval only: no keyword (BM25) search and no re-ranking. Exact codes
  and names can be missed.
* Similarity scores sit in a narrow band. Thresholds remove off-topic material but
  cannot tell that a related passage does not answer the question.
* Thresholds were calibrated on a very small sample set.
* Only the current message is used as the query; follow-ups that depend on earlier
  turns may retrieve the wrong material.
* Image retrieval relies on the image embedding alone. There is no OCR or
  captioning, so small text inside an image may not be searchable.
* Multilingual behaviour was spot-checked with one French question, not evaluated.

## Generation and image understanding

* Gemma 4 E2B is a small model. It can misread charts and diagrams, miscount,
  confuse values, and state things the sources do not say.
* The `grounded` label means a source was cited, not that the claim was verified.
* It may omit citations or cite the wrong source.
* The quantized runtime can behave differently from the BF16 weights.
* Documents can contain instructions aimed at the model (prompt injection). The
  system prompt tells it to ignore them, which is not a guarantee. The UI strips
  Markdown images from answers so they cannot trigger remote requests.

## Storage and deployment

* Local SQLite, ChromaDB and filesystem: one backend process, one machine.
* No authentication, users, rate limiting or encryption at rest. Do not expose
  the ports to a network.
* No database migrations.
* Ingestion is synchronous; a very large document blocks its request for a long
  time.
* Old answers keep a snapshot of their sources even after a source is deleted.

## Not implemented

OCR, image generation, audio, video, streaming responses, re-ranking, agents,
long-term memory.

## Possible extensions

| Idea | Note |
|---|---|
| Hybrid search (BM25 + vectors) and a re-ranker | Biggest likely gain in retrieval precision |
| Query rewriting for follow-ups | Condense history into a standalone question before retrieving |
| OCR as an optional ingestion step | Index recognized text next to the image vector |
| Page images for PDFs | Retrieve figures and scanned pages visually |
| Streaming answers | Better experience on slow hardware |
| Background ingestion queue | Progress for large uploads |
| Image generation | Needs a **separate** image-generation model; Gemma 4 outputs text only |
| Larger evaluation set with human ratings | Needed before any quality claim |
