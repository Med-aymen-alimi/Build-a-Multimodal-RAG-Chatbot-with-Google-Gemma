# 5. Multimodal embeddings and retrieval

## One space for two modalities

EmbeddingGemma 2 maps a sentence and a picture to vectors in the **same**
768-dimensional space. It was trained so that a description lands near the thing
it describes. Text-to-image search is then only a nearest-neighbour search:

1. When an image is uploaded, store its vector.
2. When a question arrives, compute the question's vector.
3. Return the image vectors with the highest cosine similarity.

No captioning step is involved, and the vector cannot be turned back into a
description. That is why the original image is kept and later handed to Gemma 4.

## Exact input formats

| Input | What is encoded |
|---|---|
| Query | `task: search result \| query: {question}` (`prompt_name="SearchQuery"`) |
| Document chunk | `title: {title} \| text: {chunk}` |
| Image | `{"image": <PIL.Image>}`, **no prompt** |

```python
model = SentenceTransformer("google/embeddinggemma-2", config_kwargs={"audio_config": None})
query = model.encode("battery life", prompt_name="SearchQuery")
doc = model.encode("title: Guide | text: The battery runs for 6.5 hours.")
picture = model.encode({"image": Image.open("diagram.png")})
```

Vectors are L2-normalized. If `KA_EMBEDDING_DIM` is below 768 they are truncated
and re-normalized (Matryoshka representation).

## Two collections, two thresholds

The comparison is valid across modalities, but the score *distributions* differ,
and the margins are narrow. On the sample data (cosine similarity):

| | Relevant items | Other items |
|---|---|---|
| Text → text | 0.57 – 0.84 | 0.46 – 0.77 |
| Text → image | 0.71 – 0.81 | 0.48 – 0.68 |

"Relevant" includes every chunk of a relevant file. The *best* relevant passage
of each question scored 0.63 – 0.84; the 0.57 minimum is a second chunk.

So the project keeps a `text_768d` and an `image_768d` collection, ranks each on
its own, takes `top_k_text` and `top_k_images` separately, and applies a separate
floor to each (`0.60` and `0.65`).

**What the thresholds can and cannot do.** They remove clearly unrelated material
(an off-topic question scored at most 0.54 against text). They cannot detect an
*unanswerable* question about a covered topic: "What is the retail price of the
robot?" scores 0.77 against passages about the robot, higher than some correct
matches. Declining such questions is Gemma's job, through the prompt.

The thresholds were chosen from 15 questions on the sample data, the same set
used in the evaluation. Treat them as a starting point and re-measure on your
own content:

```bash
python tests/evaluation/run_evaluation.py
```

## Languages

The model is multilingual and the sample set includes one French question over
English text. One example is not an evaluation of multilingual retrieval.
