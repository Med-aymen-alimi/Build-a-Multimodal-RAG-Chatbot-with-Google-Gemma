# 1. Project overview

**Lumen** is a multimodal knowledge assistant. You give it documents and images;
you ask questions in plain language; it finds the relevant passages and pictures
and answers from them, telling you which sources it used.

It exists to demonstrate, in code small enough to read in an afternoon, how four
things fit together:

| Piece | Role in this project |
|---|---|
| A multimodal **embedding model** (EmbeddingGemma 2) | Turns text and images into vectors in one shared space |
| A **vector database** (ChromaDB) | Finds the vectors closest to a question |
| **Retrieval-augmented generation** | Puts the found material in front of the model |
| A multimodal **generative model** (Gemma 4 E2B IT) | Reads the text and the pictures, writes the answer |

## What it does

* Indexes PDF, TXT, DOCX, PNG, JPEG and WEBP files, and text you type in.
* Retrieves text passages **and images** from one text question.
* Answers in two clearly separated modes:
  * **Knowledge Base**: only from retrieved sources, with citations.
  * **General Chat**: Gemma 4 alone, labelled as not grounded.
* Answers questions about an image you attach to the chat.
* Keeps conversation history, with a bounded short-term context window.
* Lets you remove or re-index any item.

## Three image workflows that are easy to confuse

| Workflow | What happens | Model used |
|---|---|---|
| **Image embedding** | An indexed image becomes a 768-number vector. No caption or text is produced. | EmbeddingGemma 2 |
| **Image retrieval** | A text question finds indexed images with nearby vectors. | EmbeddingGemma 2 |
| **Image understanding** | The original pixels are shown to the model, which describes or reads them. | Gemma 4 |

An image found by retrieval is answered by combining the last two. An image you
attach in the chat skips retrieval and goes straight to understanding; it is not
added to the knowledge base.

## Non-goals

Image generation, audio, video, OCR, agents, long-term memory, user accounts and
multi-user deployment are outside this version. See
[Limitations](11_LIMITATIONS_AND_FUTURE_WORK.md).

## The sample data

`data/samples/` describes a fictional greenhouse robot, the *Sprig-4*. Because it
does not exist, a correct answer can only come from retrieval, which makes
grounding easy to check by eye.

Next: [System architecture](02_SYSTEM_ARCHITECTURE.md).
